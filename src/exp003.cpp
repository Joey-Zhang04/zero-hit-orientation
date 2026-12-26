#include "bench.hpp"
#include <immintrin.h>
template <int D, class T> struct alignas(D == 1 ? alignof(T) : 64) Vec {
  T a[D];
};
template <int D, class T = float> struct Payload {
  using V = Vec<D, T>;
  vector<V> v, p, table;
  V sum;
  const V *delta;
  double q = 0;
  explicit Payload(int n) : v(n), p(n), table(4096) {
    mt19937 rng(147081);
    for (auto &row : table)
      for (auto &x : row.a)
        x = int(rng() % 3) - 1;
  }
  void reset() {
    memset(v.data(), 0, v.size() * sizeof(V));
    memset(p.data(), 0, p.size() * sizeof(V));
    q = 0;
  }
  void start(int x, int t) {
    delta =
        &table[(uint32_t(t) * 1664525u + uint32_t(x) * 1013904223u) & 4095u];
    sum = p[x];
  }
  [[gnu::always_inline]] inline void edge(int x, int y, bool flip) {
    if constexpr (D == 1) {
      sum.a[0] += v[y].a[0];
      p[y].a[0] += flip ? -v[x].a[0] : delta->a[0];
    } else
      for (int j = 0; j < D; j += 16) {
        auto total = _mm512_add_ps(_mm512_load_ps(sum.a + j),
                                   _mm512_load_ps(v[y].a + j));
        auto partial = _mm512_load_ps(p[y].a + j);
        partial = flip ? _mm512_sub_ps(partial, _mm512_load_ps(v[x].a + j))
                       : _mm512_add_ps(partial, _mm512_load_ps(delta->a + j));
        _mm512_store_ps(sum.a + j, total);
        _mm512_store_ps(p[y].a + j, partial);
      }
  }
  [[gnu::always_inline]] inline void evict(int y, int z) {
    if constexpr (D == 1) {
      p[z].a[0] -= v[y].a[0];
      p[y].a[0] += v[z].a[0];
    } else
      for (int j = 0; j < D; j += 16) {
        _mm512_store_ps(p[z].a + j, _mm512_sub_ps(_mm512_load_ps(p[z].a + j),
                                                  _mm512_load_ps(v[y].a + j)));
        _mm512_store_ps(p[y].a + j, _mm512_add_ps(_mm512_load_ps(p[y].a + j),
                                                  _mm512_load_ps(v[z].a + j)));
      }
  }
  [[gnu::always_inline]] inline void finish(int x, bool flip) {
    if (flip)
      p[x] = sum;
    if constexpr (D == 1) {
      q += delta->a[0] * sum.a[0];
      v[x].a[0] += delta->a[0];
    } else {
      static_assert(D % 16 == 0 && is_same_v<T, float>);
      auto dot = _mm512_setzero_ps();
      for (int j = 0; j < D; j += 16) {
        auto dx = _mm512_load_ps(delta->a + j);
        dot = _mm512_fmadd_ps(dx, _mm512_load_ps(sum.a + j), dot);
        _mm512_store_ps(v[x].a + j,
                        _mm512_add_ps(_mm512_load_ps(v[x].a + j), dx));
      }
      q += _mm512_reduce_add_ps(dot);
    }
  }
};
// Four independent signed edge-weight functions sharing scalar input values.
// Costs include computing each weight from endpoint ids, also during eviction.
struct Multi {
  vector<i64> v;
  vector<array<i64, 4>> p;
  array<i64, 4> sum{}, qs{};
  i64 q = 0;
  explicit Multi(int n) : v(n), p(n) {}
  static int weight(int x, int y, int j) {
    uint32_t h = (uint32_t(min(x, y)) * 2654435761u) ^
                 (uint32_t(max(x, y)) * 2246822519u) ^
                 (uint32_t(j + 1) * 3266489917u);
    h = (h ^ (h >> 16)) * 2246822519u;
    h = (h ^ (h >> 13)) * 3266489917u;
    return int((h ^ (h >> 16)) % 11) - 5;
  }
  void start(int x, int) { sum = p[x]; }
  void edge(int x, int y, bool flip) {
    for (int j = 0; j < 4; ++j) {
      int w = weight(x, y, j);
      sum[j] += w * v[y];
      p[y][j] += flip ? -w * v[x] : w;
    }
  }
  void evict(int y, int z) {
    for (int j = 0; j < 4; ++j) {
      int w = weight(y, z, j);
      p[z][j] -= w * v[y];
      p[y][j] += w * v[z];
    }
  }
  void finish(int x, bool flip) {
    if (flip)
      p[x] = sum;
    for (int j = 0; j < 4; ++j)
      qs[j] += sum[j];
    ++v[x];
  }
};
void bonus(Graph &g, string file) {
  ofstream csv(file);
  csv << "aggregates,method,repeat,seconds\n";
  array<i64, 4> exact{};
  for (auto [x, y] : g.edges)
    for (int j = 0; j < 4; ++j)
      exact[j] += i64(Multi::weight(x, y, j)) * g.freq[x] * g.freq[y];
  auto ms = methods(g.alpha);
  for (int r = 1; r <= 5; ++r)
    for (int i : {0, 1, 7}) {
      auto m = ms[i];
      Stats s;
      {
        Layout l(g, m);
        Scalar p(g.n);
        double sec = replay(m.policy, g, l, p, s);
        i64 total = 0;
        for (auto [x, y] : g.edges)
          total += p.v[x] * p.v[y];
        assert(total == p.q);
        csv << "1," << m.name << "," << r << "," << sec << "\n";
      }
      {
        Layout l(g, m);
        Multi p(g.n);
        double sec = replay(m.policy, g, l, p, s);
        assert(p.qs == exact);
        csv << "4," << m.name << "," << r << "," << sec << "\n";
      }
    }
}
struct Scenario {
  string name;
  Method method;
  Stats s;
};
void count_ops(const Graph &g, Scenario &a) {
  Layout l(g, a.method);
  Scalar val(g.n);
  replay<true>(a.method.policy, g, l, val, a.s);
  a.s.trace = {};
  a.s.q = {};
}
template <int D>
void measure(const Graph &g, string name, vector<Scenario> &scenarios,
             ofstream &csv) {
  double ref;
  // Independent float64 vertex accumulation and direct edge sum. No flips or
  // caches.
  {
    using V = Vec<D, double>;
    vector<V> v(g.n);
    Payload<D, double> source(1);
    for (int i = 0; i < int(g.seq.size()); ++i) {
      int x = g.seq[i];
      auto &dx =
          source.table[(uint32_t(i) * 1664525u + uint32_t(x) * 1013904223u) &
                       4095u];
      for (int j = 0; j < D; ++j)
        v[x].a[j] += dx.a[j];
    }
    ref = 0;
    for (auto [x, y] : g.edges)
      for (int j = 0; j < D; ++j)
        ref += v[x].a[j] * v[y].a[j];
  }
  Payload<D> p(g.n);
  mt19937_64 rng(147081 + D);
  for (int r = 1; r <= 5; ++r) {
    shuffle(scenarios.begin(), scenarios.end(), rng);
    for (auto &a : scenarios) {
      auto m = a.method;
      auto t0 = Clock::now();
      Layout l(g, m);
      double build = chrono::duration<double>(Clock::now() - t0).count();
      p.reset();
      Stats temp;
      double sec = replay(m.policy, g, l, p, temp);
      auto &s = a.s;
      double err = abs(p.q - ref) / max(1., abs(ref));
      auto trav = s.home + s.flush;
      auto change = m.policy == Static ? 0 : trav + s.evict;
      csv << setprecision(15) << name << "," << a.name << "," << g.alpha << ","
          << m.k << "," << D << "," << r << "," << g.seq.size() << "," << s.home
          << "," << s.flush << "," << s.evict << "," << trav << "," << change
          << "," << sec << "," << p.q << "," << ref << "," << err << ","
          << build << "," << l.bytes() << "," << 2 * g.n * sizeof(Vec<D, float>)
          << endl;
      assert(err <= 1e-5);
    }
  }
}
void suite(Graph &g, string name, vector<Scenario> scenarios, ofstream &csv) {
  for (auto &a : scenarios)
    count_ops(g, a);
#define WIDTH(d) measure<d>(g, name, scenarios, csv)
  WIDTH(1);
  WIDTH(16);
  WIDTH(64);
  WIDTH(128);
  WIDTH(256);
  WIDTH(512);
#undef WIDTH
}
Graph powerlaw() {
  // Independent synthetic ID space. Truncated power-law endpoint probabilities.
  Graph g;
  int side = 90000;
  g.n = 2 * side;
  vector<double> w(side);
  for (int i = 0; i < side; ++i)
    w[i] = pow(i + 1, -0.82);
  discrete_distribution<int> sample(w.begin(), w.end());
  mt19937_64 rng(22601);
  set<pair<int, int>> edges;
  while (edges.size() < 360000) {
    int a = sample(rng), b = sample(rng);
    edges.emplace(a, b + side);
  }
  for (auto [a, b] : edges)
    g.edges.push_back({a, b});
  g.prepare();
  return g;
}
int main(int argc, char **argv) {
  assert(argc == 3);
  string graph = argv[1], dir = argv[2];
  ofstream csv(dir + "/" + graph + "_raw.csv");
  csv << "graph,method,alpha,k,D,repeat,updates,home,flush,evict,traverse,"
         "change,seconds,q,ref,relative_error,layout_seconds,layout_bytes,"
         "payload_bytes\n";
  if (graph == "synthetic") {
    Graph g = powerlaw();
    mt19937_64 rng(22602);
    for (string pattern : {"uniform", "edge", "burst"}) {
      g.seq.clear();
      while (g.seq.size() < 120000) {
        auto [a, b] = g.edges[rng() % g.edges.size()];
        if (pattern == "uniform")
          g.seq.push_back(rng() % g.n);
        else if (pattern == "edge") {
          g.seq.push_back(a);
          g.seq.push_back(b);
        } else
          for (int i = 0; i < 8; ++i)
            g.seq.push_back(a);
      }
      g.recount();
      auto ms = methods(g.alpha);
      suite(g, pattern,
            {{"static_degen", ms[0]},
             {"unbounded_flip", ms[5]},
             {"hf_fifo_1", {"fifo1", Fifo, 1}},
             {"hf_fifo_8", {"fifo8", Fifo, 8}},
             {"hf_fifo", ms[7]}},
            csv);
    }
  } else {
    Graph g;
    g.file("data/" + graph + ".bin", true);
    g.seq.resize(min(g.seq.size(), size_t(2000000)));
    g.recount();
    vector<Scenario> scenarios;
    auto ms = methods(g.alpha);
    for (int i : {0, 1, 3, 4, 5, 7, 11})
      scenarios.push_back({ms[i].name, ms[i]});
    suite(g, graph, scenarios, csv);
    bonus(g, dir + "/" + graph + "_bonus.csv");
  }
}
