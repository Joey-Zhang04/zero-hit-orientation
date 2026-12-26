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

template <int D, class T = float> struct VecPay {
  using V = Vec<D, T>;
  vector<V> v, p, table;
  V sum;
  const V *delta = nullptr;
  double q = 0;
  explicit VecPay(int n) : v(n), p(n), table(4096) {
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
  void start_vec(int x, const V *dx) {
    delta = dx;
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

template <int D> double compute_ref_vec(const Graph &g) {
  using V = Vec<D, double>;
  vector<V> v(g.n);
  VecPay<D, double> source(1);
  for (int i = 0; i < int(g.seq.size()); ++i) {
    int x = g.seq[i];
    auto &dx =
        source.table[(uint32_t(i) * 1664525u + uint32_t(x) * 1013904223u) &
                     4095u];
    for (int j = 0; j < D; ++j)
      v[x].a[j] += dx.a[j];
  }
  double ref = 0;
  for (auto [x, y] : g.edges)
    for (int j = 0; j < D; ++j)
      ref += v[x].a[j] * v[y].a[j];
  return ref;
}

// =========================================================================
// Exp 5A: Periodic-Prefix Re-Orientation Baseline (W = 100K, 500K, 1M)
// =========================================================================
template <int D>
void run_periodic_prefix(const Graph &g, const string &gname, int cpu,
                         ofstream &csv) {
  double ref = compute_ref_vec<D>(g);
  VecPay<D> p(g.n);
  using V = Vec<D, float>;

  // First measure HF-FIFO and frozen Prefix on the same core for direct pairing
  auto run_std = [&](const Method &m) {
    Layout l(g, m);
    Scalar sc(g.n);
    Stats st;
    replay<true>(m.policy, g, l, sc, st);
    i64 trav = st.home + st.flush;
    i64 m1 = trav + st.evict;
    vector<double> secs;
    for (int r = 0; r < 5; ++r) {
      Layout l2(g, m);
      p.reset();
      Stats tmp;
      check_cpu_pin(cpu);
      double s = replay<false, false>(m.policy, g, l2, p, tmp);
      check_cpu_pin(cpu);
      assert(abs(p.q - ref) / max(1.0, abs(ref)) <= 1e-5);
      secs.push_back(s);
    }
    sort(secs.begin(), secs.end());
    csv << setprecision(15) << gname << "," << m.name << ",0," << D << ","
        << g.seq.size() << "," << m1 << ",0," << secs[2] << ",0," << secs[2]
        << endl;
  };
  run_std({"hf_fifo", Fifo, 2 * g.alpha});
  run_std({"prefix_freq_static", Static, 0});

  // Periodic-Prefix: re-orient every W updates using recent window frequencies
  for (int W : {100000, 500000, 1000000}) {
    vector<double> upd_secs, reo_secs, tot_secs;
    i64 total_m1 = 0;
    int reorients = 0;
    for (int r = 0; r < 5; ++r) {
      // Initial CSR from training counts
      vector<int> key = g.train;
      vector<int> off(g.n + 1), slots(g.edges.size());
      auto build_csr = [&](bool recompute_p) {
        fill(off.begin(), off.end(), 0);
        for (size_t e = 0; e < g.edges.size(); ++e) {
          auto [u, v] = g.edges[e];
          int tail = g.home[e];
          if (key[u] != key[v])
            tail = key[u] < key[v] ? u : v;
          ++off[tail + 1];
        }
        for (int i = 0; i < g.n; ++i)
          off[i + 1] += off[i];
        vector<int> cur = off;
        for (size_t e = 0; e < g.edges.size(); ++e) {
          auto [u, v] = g.edges[e];
          int tail = g.home[e];
          if (key[u] != key[v])
            tail = key[u] < key[v] ? u : v;
          slots[cur[tail]++] = u ^ v ^ tail;
        }
        if (recompute_p) {
          memset(p.p.data(), 0, p.p.size() * sizeof(V));
          for (int u = 0; u < g.n; ++u) {
            for (int j = off[u]; j < off[u + 1]; ++j) {
              int v = slots[j];
              if constexpr (D == 1) {
                p.p[v].a[0] += p.v[u].a[0];
              } else {
                for (int k = 0; k < D; k += 16)
                  _mm512_store_ps(p.p[v].a + k,
                                  _mm512_add_ps(_mm512_load_ps(p.p[v].a + k),
                                                _mm512_load_ps(p.v[u].a + k)));
              }
            }
          }
        }
      };
      p.reset();
      build_csr(false);
      vector<int> win_freq(g.n, 0);
      double t_upd = 0.0, t_reo = 0.0;
      i64 m1 = 0;
      int nreo = 0;
      int N = int(g.seq.size());
      check_cpu_pin(cpu);
      for (int base = 0; base < N; base += W) {
        int end = min(N, base + W);
        if (base > 0) {
          auto tr0 = Clock::now();
          key.swap(win_freq);
          fill(win_freq.begin(), win_freq.end(), 0);
          build_csr(true);
          t_reo += chrono::duration<double>(Clock::now() - tr0).count();
          ++nreo;
        }
        auto tu0 = Clock::now();
        for (int i = base; i < end; ++i) {
          int x = g.seq[i];
          ++win_freq[x];
          p.start(x, i);
          int s = off[x], e = off[x + 1];
          if (r == 0)
            m1 += (e - s);
          for (int j = s; j < e; ++j)
            p.edge(x, slots[j], false);
          p.finish(x, false);
        }
        t_upd += chrono::duration<double>(Clock::now() - tu0).count();
      }
      check_cpu_pin(cpu);
      assert(abs(p.q - ref) / max(1.0, abs(ref)) <= 1e-5);
      if (r == 0) {
        total_m1 = m1;
        reorients = nreo;
      }
      upd_secs.push_back(t_upd);
      reo_secs.push_back(t_reo);
      tot_secs.push_back(t_upd + t_reo);
    }
    sort(upd_secs.begin(), upd_secs.end());
    sort(reo_secs.begin(), reo_secs.end());
    sort(tot_secs.begin(), tot_secs.end());
    csv << setprecision(15) << gname << ",periodic_prefix," << W << "," << D
        << "," << g.seq.size() << "," << total_m1 << "," << reorients << ","
        << upd_secs[2] << "," << reo_secs[2] << "," << tot_secs[2] << endl;
  }
}

// =========================================================================
// Exp 5B: Micro-Batch Coalesced Updates (B = 1, 8, 32, 128, 512) at D=512
// =========================================================================
template <int D>
void run_microbatch(const Graph &g, const string &gname, int cpu,
                    ofstream &csv) {
  double ref = compute_ref_vec<D>(g);
  using V = Vec<D, float>;
  VecPay<D> p(g.n);
  vector<Method> ms = {
      {"static_degen", Static, 0},
      {"ivme_static", Static, 0},
      {"prefix_freq_static", Static, 0},
      {"unbounded_flip", Unlimited, 0},
      {"hf_fifo", Fifo, 2 * g.alpha},
  };

  for (int B : {1, 8, 32, 128, 512}) {
    // Precompute coalesced vertex-update stream for batch size B
    vector<int> b_verts;
    vector<V> b_deltas;
    vector<int> mark(g.n, -1);
    vector<int> touched;
    int N = int(g.seq.size());
    for (int base = 0; base < N; base += B) {
      int end = min(N, base + B);
      touched.clear();
      for (int i = base; i < end; ++i) {
        int x = g.seq[i];
        const V &dx =
            p.table[(uint32_t(i) * 1664525u + uint32_t(x) * 1013904223u) &
                    4095u];
        if (mark[x] < 0) {
          mark[x] = int(b_verts.size());
          b_verts.push_back(x);
          b_deltas.push_back(dx);
          touched.push_back(x);
        } else {
          V &dst = b_deltas[mark[x]];
          for (int k = 0; k < D; k += 16)
            _mm512_store_ps(
                dst.a + k,
                _mm512_add_ps(_mm512_load_ps(dst.a + k), _mm512_load_ps(dx.a + k)));
        }
      }
      for (int x : touched)
        mark[x] = -1;
    }

    int M = int(b_verts.size());
    for (const auto &m : ms) {
      vector<double> secs;
      i64 total_m1 = 0;
      for (int r = 0; r < 5; ++r) {
        Layout l(g, m);
        p.reset();
        i64 m1 = 0;
        check_cpu_pin(cpu);
        auto t0 = Clock::now();
        if (m.policy == Static) {
          for (int i = 0; i < M; ++i) {
            int x = b_verts[i];
            auto &h = l.h[x];
            p.start_vec(x, &b_deltas[i]);
            if (r == 0)
              m1 += h.len;
            for (int j = h.start; j < h.start + h.len; ++j)
              p.edge(x, l.slots[j], false);
            p.finish(x, false);
          }
        } else if (m.policy == Unlimited) {
          for (int i = 0; i < M; ++i) {
            int x = b_verts[i];
            auto &h = l.h[x];
            auto &rev = l.c[x];
            p.start_vec(x, &b_deltas[i]);
            if (r == 0)
              m1 += h.len + rev.len;
            while (rev.len) {
              int y = l.pop(rev);
              p.edge(x, y, true);
              l.push(l.h[y], x);
            }
            while (h.len) {
              int y = l.pop(h);
              p.edge(x, y, true);
              l.push(l.c[y], x);
            }
            p.finish(x, true);
          }
        } else {
          for (int i = 0; i < M; ++i) {
            int x = b_verts[i];
            auto &h = l.h[x];
            auto &rev = l.c[x];
            p.start_vec(x, &b_deltas[i]);
            if (r == 0)
              m1 += h.len + rev.len;
            while (rev.len) {
              int y = l.pop(rev);
              p.edge(x, y, true);
              l.push(l.h[y], x);
            }
            while (h.len) {
              int y = l.pop(h);
              p.edge(x, y, true);
              auto &rc = l.c[y];
              if (rc.len == rc.cap) {
                int z = l.pop(rc);
                p.evict(y, z);
                l.push(l.h[z], y);
                if (r == 0)
                  ++m1;
              }
              l.push(rc, x);
            }
            p.finish(x, true);
          }
        }
        double sec = chrono::duration<double>(Clock::now() - t0).count();
        check_cpu_pin(cpu);
        assert(abs(p.q - ref) / max(1.0, abs(ref)) <= 1e-5);
        if (r == 0)
          total_m1 = m1;
        secs.push_back(sec);
      }
      sort(secs.begin(), secs.end());
      csv << setprecision(15) << gname << "," << m.name << "," << B << "," << D
          << "," << N << "," << M << "," << total_m1 << "," << secs[2] << endl;
    }
  }
}

// =========================================================================
// Exp 4: Dynamic Topology Stream (Real Edge Insertions & Sliding Deletions)
// =========================================================================
enum class DynMode { StaticHome, DynIVMe, UnboundedFlip, HFFifo };

template <int D> struct DynEngine {
  using V = Vec<D, float>;
  struct EdgeRec {
    int u, v;
    bool rev;
    EdgeRec *prev, *next;
  };
  struct List {
    EdgeRec *head = nullptr, *tail = nullptr;
    int n = 0;
  };
  struct Node {
    List h, c;
    int homes = 0, deg = 0;
  };
  int n, cap;
  DynMode mode;
  vector<Node> nodes;
  vector<V> val, sig, table;
  V sum;
  double q = 0;
  i64 m1 = 0, peak_m1 = 0, inserts = 0, erases = 0, home_flips = 0;
  vector<EdgeRec> pool;
  size_t pool_top = 0;

  DynEngine(int n_, int cap_, DynMode mode_, size_t max_edges)
      : n(n_), cap(cap_), mode(mode_), nodes(n_), val(n_), sig(n_), table(4096),
        pool(max_edges + 16) {
    mt19937 rng(147081);
    for (auto &row : table)
      for (auto &x : row.a)
        x = int(rng() % 3) - 1;
    memset(val.data(), 0, val.size() * sizeof(V));
    memset(sig.data(), 0, sig.size() * sizeof(V));
  }
  void append(List &l, EdgeRec *e, bool rev) {
    e->rev = rev;
    e->prev = l.tail;
    e->next = nullptr;
    if (l.tail)
      l.tail->next = e;
    else
      l.head = e;
    l.tail = e;
    ++l.n;
  }
  void unlink(List &l, EdgeRec *e) {
    if (e->prev)
      e->prev->next = e->next;
    else
      l.head = e->next;
    if (e->next)
      e->next->prev = e->prev;
    else
      l.tail = e->prev;
    --l.n;
  }
  inline void vec_add(V &dst, const V &src) {
    if constexpr (D == 1)
      dst.a[0] += src.a[0];
    else
      for (int k = 0; k < D; k += 16)
        _mm512_store_ps(
            dst.a + k,
            _mm512_add_ps(_mm512_load_ps(dst.a + k), _mm512_load_ps(src.a + k)));
  }
  inline void vec_sub(V &dst, const V &src) {
    if constexpr (D == 1)
      dst.a[0] -= src.a[0];
    else
      for (int k = 0; k < D; k += 16)
        _mm512_store_ps(
            dst.a + k,
            _mm512_sub_ps(_mm512_load_ps(dst.a + k), _mm512_load_ps(src.a + k)));
  }
  inline double vec_dot(const V &a, const V &b) {
    if constexpr (D == 1)
      return double(a.a[0]) * double(b.a[0]);
    auto dot = _mm512_setzero_ps();
    for (int k = 0; k < D; k += 16)
      dot = _mm512_fmadd_ps(_mm512_load_ps(a.a + k), _mm512_load_ps(b.a + k),
                            dot);
    return double(_mm512_reduce_add_ps(dot));
  }
  EdgeRec *insert(int u, int v, bool use_pref_u) {
    int a = u, b = v;
    if (!use_pref_u) {
      if (mode == DynMode::DynIVMe) {
        if (nodes[u].deg > nodes[v].deg)
          swap(a, b);
      } else {
        if (nodes[u].homes > nodes[v].homes)
          swap(a, b);
      }
    }
    EdgeRec *e = &pool[pool_top++];
    e->u = a;
    e->v = b;
    e->rev = false;
    append(nodes[a].h, e, false);
    ++nodes[a].homes;
    ++nodes[a].deg;
    ++nodes[b].deg;
    vec_add(sig[b], val[a]);
    q += vec_dot(val[a], val[b]);
    ++inserts;
    return e;
  }
  void erase(EdgeRec *e) {
    int tail = e->rev ? e->v : e->u;
    int head = e->rev ? e->u : e->v;
    unlink(e->rev ? nodes[e->v].c : nodes[e->u].h, e);
    vec_sub(sig[head], val[tail]);
    q -= vec_dot(val[e->u], val[e->v]);
    --nodes[e->u].homes;
    --nodes[e->u].deg;
    --nodes[e->v].deg;
    ++erases;
  }
  void flip(EdgeRec *e) {
    int tail = e->rev ? e->v : e->u;
    int head = e->rev ? e->u : e->v;
    vec_sub(sig[head], val[tail]);
    vec_add(sig[tail], val[head]);
    unlink(e->rev ? nodes[e->v].c : nodes[e->u].h, e);
    append(e->rev ? nodes[head].h : nodes[head].c, e, !e->rev);
  }
  void update(int x, int step) {
    const V &dx =
        table[(uint32_t(step) * 1664525u + uint32_t(x) * 1013904223u) & 4095u];
    auto &nx = nodes[x];
    i64 work = 0;
    if (mode == DynMode::StaticHome || mode == DynMode::DynIVMe) {
      sum = sig[x];
      for (EdgeRec *e = nx.h.head; e; e = e->next) {
        int y = e->v;
        vec_add(sum, val[y]);
        vec_add(sig[y], dx);
        ++work;
      }
      q += vec_dot(dx, sum);
      vec_add(val[x], dx);
    } else {
      while (nx.c.head) {
        EdgeRec *e = nx.c.head;
        flip(e);
        ++work;
      }
      while (nx.h.head) {
        EdgeRec *e = nx.h.head;
        int y = e->v;
        if (mode == DynMode::HFFifo && nodes[y].c.n == cap) {
          flip(nodes[y].c.head);
          ++work;
        }
        flip(e);
        ++work;
      }
      q += vec_dot(dx, sig[x]);
      vec_add(val[x], dx);
    }
    m1 += work;
    if (work > peak_m1)
      peak_m1 = work;
  }
};

struct DynEvent {
  int u, v;
};

static vector<DynEvent> load_chronological_events(const string &gname,
                                                  int &out_n,
                                                  vector<Edge> &prefix_edges,
                                                  vector<int> &prefix_home,
                                                  int &out_alpha, int &cut_idx) {
  Graph g;
  g.file("data/" + gname + ".bin", true);
  out_n = g.n;
  out_alpha = g.alpha;
  prefix_edges = g.edges;
  prefix_home = g.home;
  // Reconstruct held-out event pairs directly from g.seq (every 2 entries = 1 event)
  vector<DynEvent> evs;
  evs.reserve(g.seq.size() / 2);
  for (size_t i = 0; i + 1 < g.seq.size(); i += 2)
    evs.push_back({g.seq[i], g.seq[i + 1]});
  cut_idx = int(evs.size());
  return evs;
}

template <int D>
void run_dynamic_stream(const string &gname, int cpu, ofstream &csv) {
  int n = 0, alpha = 0, dummy_cut = 0;
  vector<Edge> init_edges;
  vector<int> init_home;
  auto evs = load_chronological_events(gname, n, init_edges, init_home, alpha,
                                       dummy_cut);
  // Limit held-out dynamic stream to 500,000 events (= 1,000,000 value updates + dynamic inserts/erases)
  size_t E_lim = min(evs.size(), size_t(500000));
  evs.resize(E_lim);

  for (string regime : {"insert_only", "sliding_window"}) {
    // Independent exact FP64 reference over the live edge set at the end
    double ref = 0.0;
    size_t win_sz = E_lim / 2;
    {
      using VD = Vec<D, double>;
      vector<VD> v(n);
      VecPay<D, double> src(1);
      unordered_map<uint64_t, int> live_cnt;
      live_cnt.reserve(init_edges.size() * 2);
      auto key_of = [](int a, int b) -> uint64_t {
        if (a > b)
          swap(a, b);
        return (uint64_t(uint32_t(a)) << 32) | uint32_t(b);
      };
      for (auto [u, w] : init_edges)
        live_cnt[key_of(u, w)] = 1;
      for (size_t i = 0; i < E_lim; ++i) {
        auto [u, w] = evs[i];
        uint64_t k = key_of(u, w);
        ++live_cnt[k];
        if (regime == "sliding_window" && i >= win_sz) {
          auto [ou, ow] = evs[i - win_sz];
          uint64_t ok = key_of(ou, ow);
          auto it = live_cnt.find(ok);
          if (it != live_cnt.end() && --(it->second) == 0)
            live_cnt.erase(it);
        }
        for (int side = 0; side < 2; ++side) {
          int x = side == 0 ? u : w;
          int step = int(2 * i + side);
          auto &dx = src.table[(uint32_t(step) * 1664525u +
                                uint32_t(x) * 1013904223u) &
                               4095u];
          for (int j = 0; j < D; ++j)
            v[x].a[j] += dx.a[j];
        }
      }
      for (auto &[k, cnt] : live_cnt) {
        if (cnt <= 0)
          continue;
        int a = int(k >> 32), b = int(k & 0xffffffffu);
        for (int j = 0; j < D; ++j)
          ref += v[a].a[j] * v[b].a[j];
      }
    }

    auto key_of = [](int a, int b) -> uint64_t {
      if (a > b)
        swap(a, b);
      return (uint64_t(uint32_t(a)) << 32) | uint32_t(b);
    };

    vector<pair<string, DynMode>> modes = {
        {"dyn_static_home", DynMode::StaticHome},
        {"dyn_ivme", DynMode::DynIVMe},
        {"dyn_unbounded_flip", DynMode::UnboundedFlip},
        {"dyn_hf_fifo", DynMode::HFFifo},
    };
    for (auto &[mname, mode] : modes) {
      vector<double> t_tot, t_topo, t_upd;
      i64 last_m1 = 0, last_peak = 0, last_ins = 0, last_era = 0;
      for (int r = 0; r < 3; ++r) {
        DynEngine<D> eng(n, 2 * alpha, mode, init_edges.size() + E_lim + 16);
        unordered_map<uint64_t, pair<typename DynEngine<D>::EdgeRec *, int>>
            edge_map;
        edge_map.reserve(init_edges.size() * 2);
        for (size_t i = 0; i < init_edges.size(); ++i) {
          int u = init_home[i];
          int v = init_edges[i].a ^ init_edges[i].b ^ u;
          auto *rec = eng.insert(u, v, true);
          edge_map[key_of(u, v)] = {rec, 1};
        }
        eng.inserts = 0;
        eng.erases = 0;
        double topo_s = 0.0, upd_s = 0.0;
        check_cpu_pin(cpu);
        for (size_t i = 0; i < E_lim; ++i) {
          auto [u, w] = evs[i];
          uint64_t k = key_of(u, w);
          auto tt0 = Clock::now();
          auto it = edge_map.find(k);
          if (it == edge_map.end()) {
            auto *rec = eng.insert(u, w, false);
            edge_map.emplace(k, make_pair(rec, 1));
          } else {
            ++(it->second.second);
          }
          if (regime == "sliding_window" && i >= win_sz) {
            auto [ou, ow] = evs[i - win_sz];
            uint64_t ok = key_of(ou, ow);
            auto oit = edge_map.find(ok);
            if (oit != edge_map.end() && --(oit->second.second) == 0) {
              eng.erase(oit->second.first);
              edge_map.erase(oit);
            }
          }
          topo_s += chrono::duration<double>(Clock::now() - tt0).count();

          auto tu0 = Clock::now();
          eng.update(u, int(2 * i));
          eng.update(w, int(2 * i + 1));
          upd_s += chrono::duration<double>(Clock::now() - tu0).count();
        }
        check_cpu_pin(cpu);
        double err = abs(eng.q - ref) / max(1.0, abs(ref));
        assert(err <= 1e-4);
        t_topo.push_back(topo_s);
        t_upd.push_back(upd_s);
        t_tot.push_back(topo_s + upd_s);
        last_m1 = eng.m1;
        last_peak = eng.peak_m1;
        last_ins = eng.inserts;
        last_era = eng.erases;
      }
      sort(t_topo.begin(), t_topo.end());
      sort(t_upd.begin(), t_upd.end());
      sort(t_tot.begin(), t_tot.end());
      csv << setprecision(15) << gname << "," << regime << "," << mname << ","
          << D << "," << (2 * E_lim) << "," << last_ins << "," << last_era
          << "," << last_m1 << "," << last_peak << "," << t_topo[1] << ","
          << t_upd[1] << "," << t_tot[1] << endl;
    }
  }
}

int main(int argc, char **argv) {
  if (argc != 3) {
    cerr << "Usage: exp005_dynamic_periodic_batch <out_dir> <cpu>\n";
    return 1;
  }
  string dir = argv[1];
  int cpu = stoi(argv[2]);
  check_cpu_pin(cpu);

  ofstream f_pp(dir + "/periodic_prefix.csv");
  f_pp << "graph,method,window,D,updates,m1,reorients,update_seconds,"
          "reorient_seconds,total_seconds\n";

  ofstream f_mb(dir + "/microbatch.csv");
  f_mb << "graph,method,batch_size,D,raw_updates,coalesced_updates,m1,"
          "median_seconds\n";

  ofstream f_dyn(dir + "/dynamic_stream.csv");
  f_dyn << "graph,regime,method,D,updates,edge_inserts,edge_erases,m1,peak_m1,"
           "topo_seconds,update_seconds,total_seconds\n";

  for (string name : {"wiki", "super", "askubuntu", "stackoverflow"}) {
    cerr << "[exp005] Loading " << name << "..." << endl;
    Graph g;
    g.file("data/" + name + ".bin", true);
    g.seq.resize(min(g.seq.size(), size_t(2000000)));
    g.recount();

    cerr << "[exp005]   Exp5A Periodic-Prefix (" << name << ") D=64,512"
         << endl;
    run_periodic_prefix<64>(g, name, cpu, f_pp);
    run_periodic_prefix<512>(g, name, cpu, f_pp);

    cerr << "[exp005]   Exp5B Micro-Batch (" << name << ") D=512" << endl;
    run_microbatch<512>(g, name, cpu, f_mb);

    cerr << "[exp005]   Exp4 Dynamic Topology Stream (" << name << ") D=1,64"
         << endl;
    run_dynamic_stream<1>(name, cpu, f_dyn);
    run_dynamic_stream<64>(name, cpu, f_dyn);
  }
  cerr << "[exp005] DONE." << endl;
  return 0;
}
