#include "bench.hpp"
#include <immintrin.h>
#include <sched.h>

static void check_cpu_pin(int cpu) {
  cpu_set_t mask;
  if (sched_getaffinity(0, sizeof(mask), &mask) != 0 ||
      CPU_COUNT(&mask) != 1 || sched_getcpu() != cpu)
    throw runtime_error("Incorrect CPU affinity");
}

template <int D, class T> struct alignas(D == 1 ? alignof(T) : 64) Vec {
  T a[D];
};

template <int D, class T = float> struct PhasePay {
  using V = Vec<D, T>;
  vector<V> v, p, table;
  V sum;
  const V *delta = nullptr;
  double q = 0;
  explicit PhasePay(int n) : v(n), p(n), table(4096) {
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

// Exp 6A: Synthetic Burst Length L x Payload Width D x Drift Phase Diagram
template <int D>
void eval_phase_cell(const Graph &g, int burst_len, double drift_frac, int cpu,
                     ofstream &csv) {
  PhasePay<D> p(g.n);
  vector<Method> ms = {
      {"static_degen", Static, 0},
      {"prefix_freq_static", Static, 0},
      {"hf_fifo", Fifo, 2 * g.alpha},
  };
  double secs[3] = {0, 0, 0};
  i64 m1s[3] = {0, 0, 0};
  double qs[3] = {0, 0, 0};
  for (int i = 0; i < 3; ++i) {
    Layout lc(g, ms[i]);
    Scalar sc(g.n);
    Stats st;
    replay<true>(ms[i].policy, g, lc, sc, st);
    m1s[i] = st.home + st.flush + st.evict;
    vector<double> rsecs;
    for (int r = 0; r < 3; ++r) {
      Layout l(g, ms[i]);
      p.reset();
      Stats tmp;
      check_cpu_pin(cpu);
      double s = replay<false, false>(ms[i].policy, g, l, p, tmp);
      check_cpu_pin(cpu);
      rsecs.push_back(s);
      qs[i] = p.q;
    }
    sort(rsecs.begin(), rsecs.end());
    secs[i] = rsecs[1];
  }
  assert(abs(qs[0] - qs[2]) / max(1.0, abs(qs[0])) <= 1e-4);
  assert(abs(qs[1] - qs[2]) / max(1.0, abs(qs[1])) <= 1e-4);
  csv << setprecision(15) << burst_len << "," << drift_frac << "," << D << ","
      << g.seq.size() << "," << m1s[0] << "," << m1s[1] << "," << m1s[2] << ","
      << secs[0] << "," << secs[1] << "," << secs[2] << ","
      << (secs[0] / secs[2]) << "," << (secs[1] / secs[2]) << endl;
}

static void run_phase_diagram(int cpu, ofstream &csv) {
  Graph base;
  int side = 60000;
  base.n = 2 * side;
  vector<double> w(side);
  for (int i = 0; i < side; ++i)
    w[i] = pow(i + 1, -0.82);
  discrete_distribution<int> sample(w.begin(), w.end());
  mt19937_64 rng(22601);
  set<pair<int, int>> edges;
  while (edges.size() < 240000) {
    int a = sample(rng), b = sample(rng);
    edges.emplace(a, b + side);
  }
  for (auto [a, b] : edges)
    base.edges.push_back({a, b});
  base.prepare();

  // Build vertex order by degree for controlled hot-set drift
  vector<int> by_deg(base.n);
  iota(by_deg.begin(), by_deg.end(), 0);
  sort(by_deg.begin(), by_deg.end(),
       [&](int a, int b) { return base.deg[a] > base.deg[b]; });

  // Training counts: top hubs frequent in training
  base.train.assign(base.n, 1);
  for (int i = 0; i < 5000; ++i)
    base.train[by_deg[i]] = 10000 - i;

  for (double drift : {0.0, 0.5, 1.0}) {
    // drift=0.0: same hot set as training; drift=0.5: 50% shifted; drift=1.0: disjoint hot set
    int shift = int(drift * 5000);
    for (int L : {1, 2, 4, 8, 16, 32}) {
      mt19937_64 grng(147081 + L * 100 + int(drift * 10));
      base.seq.clear();
      base.seq.reserve(240000);
      while (base.seq.size() < 240000) {
        // Pick a vertex from shifted hot pool (70% hot, 30% uniform)
        int x;
        if (grng() % 10 < 7) {
          int idx = shift + int(grng() % 5000);
          x = by_deg[idx];
        } else {
          x = int(grng() % base.n);
        }
        for (int b = 0; b < L && base.seq.size() < 240000; ++b)
          base.seq.push_back(x);
      }
      base.recount();
      eval_phase_cell<1>(base, L, drift, cpu, csv);
      eval_phase_cell<16>(base, L, drift, cpu, csv);
      eval_phase_cell<64>(base, L, drift, cpu, csv);
      eval_phase_cell<256>(base, L, drift, cpu, csv);
      eval_phase_cell<512>(base, L, drift, cpu, csv);
    }
  }
}

// Exp 6B: Full 63.5M-Event Stack Overflow Long-Horizon Drift & Stability
// Reads prepared binary stream of remaining events (53.5M events = 107M updates)
// mapped to the 10M-prefix vertex IDs (or skips unseen vertices cleanly).
static void run_so_full_horizon(const string &seq_path, int cpu,
                                ofstream &csv) {
  Graph g;
  g.file("data/stackoverflow.bin", true);
  FILE *f = fopen(seq_path.c_str(), "rb");
  if (!f) {
    cerr << "[exp006] Skipping 63.5M horizon (missing " << seq_path << ")\n";
    return;
  }
  size_t total_u = 0;
  assert(fread(&total_u, sizeof(size_t), 1, f) == 1);
  vector<int> full_seq(total_u);
  assert(fread(full_seq.data(), sizeof(int), total_u, f) == total_u);
  fclose(f);
  cerr << "[exp006] Loaded SO full horizon updates: " << total_u << endl;

  // Evaluate in 10M-update epochs across the full 107M updates for Prefix, IVMe, Unbounded Flip, HF-FIFO
  const size_t EPOCH = 10000000;
  vector<Method> ms = {
      {"ivme_static", Static, 0},
      {"prefix_freq_static", Static, 0},
      {"unbounded_flip", Unlimited, 0},
      {"hf_fifo", Fifo, 2 * g.alpha},
  };
  vector<i64> final_qs(ms.size(), 0);
  for (size_t mi = 0; mi < ms.size(); ++mi) {
    const auto &m = ms[mi];
    Layout l(g, m);
    Scalar sc(g.n);
    check_cpu_pin(cpu);
    for (size_t base = 0; base < total_u; base += EPOCH) {
      size_t end = min(total_u, base + EPOCH);
      i64 ep_m1 = 0;
      int ep_peak = 0;
      auto t0 = Clock::now();
      if (m.policy == Static) {
        for (size_t i = base; i < end; ++i) {
          int x = full_seq[i];
          auto &h = l.h[x];
          sc.start(x, int(i));
          ep_m1 += h.len;
          if (h.len > ep_peak)
            ep_peak = h.len;
          for (int j = h.start; j < h.start + h.len; ++j)
            sc.edge(x, l.slots[j], false);
          sc.finish(x, false);
        }
      } else if (m.policy == Unlimited) {
        for (size_t i = base; i < end; ++i) {
          int x = full_seq[i];
          auto &h = l.h[x];
          auto &rev = l.c[x];
          sc.start(x, int(i));
          int w = h.len + rev.len;
          ep_m1 += w;
          if (w > ep_peak)
            ep_peak = w;
          while (rev.len) {
            int y = l.pop(rev);
            sc.edge(x, y, true);
            l.push(l.h[y], x);
          }
          while (h.len) {
            int y = l.pop(h);
            sc.edge(x, y, true);
            l.push(l.c[y], x);
          }
          sc.finish(x, true);
        }
      } else {
        for (size_t i = base; i < end; ++i) {
          int x = full_seq[i];
          auto &h = l.h[x];
          auto &rev = l.c[x];
          sc.start(x, int(i));
          int w = h.len + rev.len;
          while (rev.len) {
            int y = l.pop(rev);
            sc.edge(x, y, true);
            l.push(l.h[y], x);
          }
          while (h.len) {
            int y = l.pop(h);
            sc.edge(x, y, true);
            auto &rc = l.c[y];
            if (rc.len == rc.cap) {
              int z = l.pop(rc);
              sc.evict(y, z);
              l.push(l.h[z], y);
              ++w;
            }
            l.push(rc, x);
          }
          sc.finish(x, true);
          ep_m1 += w;
          if (w > ep_peak)
            ep_peak = w;
        }
      }
      double sec = chrono::duration<double>(Clock::now() - t0).count();
      size_t ep_u = end - base;
      csv << setprecision(15) << m.name << "," << (base / EPOCH + 1) << ","
          << ep_u << "," << ep_m1 << "," << (double(ep_m1) / ep_u) << ","
          << ep_peak << "," << sec << "," << l.bytes() << endl;
    }
    check_cpu_pin(cpu);
    final_qs[mi] = sc.q;
    if (mi > 0)
      assert(final_qs[mi] == final_qs[0]);
  }
}

int main(int argc, char **argv) {
  if (argc != 4) {
    cerr << "Usage: exp006_phase_scale <out_dir> <cpu> <so_full_seq_bin>\n";
    return 1;
  }
  string dir = argv[1];
  int cpu = stoi(argv[2]);
  string so_seq = argv[3];
  check_cpu_pin(cpu);

  cerr << "[exp006] Running Exp6A synthetic phase diagram..." << endl;
  ofstream f_ph(dir + "/phase_diagram.csv");
  f_ph << "burst_len,drift_frac,D,updates,degen_m1,prefix_m1,fifo_m1,"
          "degen_sec,prefix_sec,fifo_sec,speedup_over_degen,"
          "speedup_over_prefix\n";
  run_phase_diagram(cpu, f_ph);

  cerr << "[exp006] Running Exp6B Stack Overflow 63.5M horizon..." << endl;
  ofstream f_so(dir + "/so_full_63m.csv");
  f_so << "method,epoch,updates,m1,mean_m1,peak_m1,seconds,layout_bytes\n";
  run_so_full_horizon(so_seq, cpu, f_so);

  cerr << "[exp006] DONE." << endl;
  return 0;
}
