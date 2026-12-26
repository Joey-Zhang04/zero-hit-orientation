#include "bench.hpp"
#include <immintrin.h>
#include <linux/perf_event.h>
#include <sched.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <unistd.h>

static void check_cpu_pin(int cpu) {
  cpu_set_t mask;
  if (sched_getaffinity(0, sizeof(mask), &mask) != 0 ||
      CPU_COUNT(&mask) != 1 || sched_getcpu() != cpu)
    throw runtime_error("Incorrect CPU affinity");
}

struct PmuGroup {
  int fds[4] = {-1, -1, -1, -1};
  bool ok = false;
  static int open_ev(uint64_t cfg) {
    struct perf_event_attr pe {};
    pe.type = PERF_TYPE_HARDWARE;
    pe.size = sizeof(pe);
    pe.config = cfg;
    pe.disabled = 1;
    pe.exclude_kernel = 1;
    pe.exclude_hv = 1;
    return (int)syscall(__NR_perf_event_open, &pe, 0, -1, -1, 0);
  }
  PmuGroup() {
    uint64_t cfgs[4] = {PERF_COUNT_HW_CPU_CYCLES, PERF_COUNT_HW_INSTRUCTIONS,
                        PERF_COUNT_HW_CACHE_MISSES,
                        PERF_COUNT_HW_BRANCH_MISSES};
    ok = true;
    for (int i = 0; i < 4; ++i) {
      fds[i] = open_ev(cfgs[i]);
      if (fds[i] < 0)
        ok = false;
    }
  }
  ~PmuGroup() {
    for (int fd : fds)
      if (fd >= 0)
        close(fd);
  }
  void start() {
    if (!ok)
      return;
    for (int fd : fds) {
      ioctl(fd, PERF_EVENT_IOC_RESET, 0);
      ioctl(fd, PERF_EVENT_IOC_ENABLE, 0);
    }
  }
  void stop(uint64_t out[4]) {
    for (int i = 0; i < 4; ++i)
      out[i] = 0;
    if (!ok)
      return;
    for (int i = 0; i < 4; ++i) {
      ioctl(fds[i], PERF_EVENT_IOC_DISABLE, 0);
      ssize_t n = read(fds[i], &out[i], sizeof(uint64_t));
      if (n != sizeof(uint64_t))
        out[i] = 0;
    }
  }
};

template <int D, class T> struct alignas(D == 1 ? alignof(T) : 64) Vec {
  T a[D];
};

template <int D, class T = float> struct Payload {
  using V = Vec<D, T>;
  vector<V> v, p, table;
  V sum;
  const V *delta = nullptr;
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

template <int D> double compute_ref(const Graph &g) {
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
  double ref = 0;
  for (auto [x, y] : g.edges)
    for (int j = 0; j < D; ++j)
      ref += v[x].a[j] * v[y].a[j];
  return ref;
}

struct OpSummary {
  i64 home = 0, flush = 0, evict = 0, trav = 0, change = 0, inspections = 0;
  int peak_m1 = 0;
};

OpSummary count_ops(const Graph &g, const Method &m) {
  Layout l(g, m);
  Scalar val(g.n);
  Stats s;
  replay<true>(m.policy, g, l, val, s);
  OpSummary o;
  o.home = s.home;
  o.flush = s.flush;
  o.evict = s.evict;
  o.trav = s.home + s.flush;
  o.change = m.policy == Static ? 0 : o.trav + s.evict;
  o.inspections = s.inspections;
  o.peak_m1 = s.trace.empty() ? 0 : *max_element(s.trace.begin(), s.trace.end());
  return o;
}

template <int D>
void run_tail_latency(const Graph &g, const string &gname, int cpu,
                      ofstream &csv) {
  double ref = compute_ref<D>(g);
  vector<Method> ms = {
      {"static_degen", Static, 0},
      {"ivme_static", Static, 0},
      {"prefix_freq_static", Static, 0},
      {"unbounded_flip", Unlimited, 0},
      {"hf_fifo", Fifo, 2 * g.alpha},
  };
  Payload<D> p(g.n);
  for (const auto &m : ms) {
    auto ops = count_ops(g, m);
    Layout l(g, m);
    p.reset();
    Stats s;
    check_cpu_pin(cpu);
    double bulk_sec = replay<false, false>(m.policy, g, l, p, s);
    check_cpu_pin(cpu);
    double err_bulk = abs(p.q - ref) / max(1.0, abs(ref));
    assert(err_bulk <= 1e-5);

    Layout l2(g, m);
    p.reset();
    Stats sl;
    check_cpu_pin(cpu);
    double inst_sec = replay<false, true>(m.policy, g, l2, p, sl);
    check_cpu_pin(cpu);
    double err_lat = abs(p.q - ref) / max(1.0, abs(ref));
    assert(err_lat <= 1e-5);

    auto &v = sl.trace;
    double mean_ns =
        accumulate(v.begin(), v.end(), 0.0) / max<size_t>(1, v.size());
    sort(v.begin(), v.end());
    auto pct = [&](double q) -> int {
      size_t idx = min(v.size() - 1,
                       (size_t)ceil(q * double(v.size())) - (q > 0 ? 1 : 0));
      return v[idx];
    };
    size_t gt10us = v.end() - upper_bound(v.begin(), v.end(), 10000);
    size_t gt100us = v.end() - upper_bound(v.begin(), v.end(), 100000);
    csv << setprecision(15) << gname << "," << m.name << "," << g.alpha << ","
        << m.k << "," << D << "," << g.seq.size() << "," << ops.peak_m1 << ","
        << bulk_sec << "," << inst_sec << "," << mean_ns << "," << pct(0.50)
        << "," << pct(0.95) << "," << pct(0.99) << "," << pct(0.999) << ","
        << pct(0.9999) << "," << v.back() << "," << gt10us << "," << gt100us
        << "," << err_lat << endl;
  }
}

template <int D>
void run_policy_cap(const Graph &g, const string &gname, int cpu,
                    const vector<Method> &ms, int repeats, ofstream &csv) {
  double ref = compute_ref<D>(g);
  vector<OpSummary> ops(ms.size());
  for (size_t i = 0; i < ms.size(); ++i)
    ops[i] = count_ops(g, ms[i]);

  Payload<D> p(g.n);
  vector<vector<double>> times(ms.size());
  vector<double> builds(ms.size(), 0.0);
  vector<size_t> lbytes(ms.size(), 0);

  mt19937_64 rng(147081 + D * 17);
  vector<int> order(ms.size());
  iota(order.begin(), order.end(), 0);

  for (int r = 1; r <= repeats; ++r) {
    shuffle(order.begin(), order.end(), rng);
    for (int idx : order) {
      const auto &m = ms[idx];
      auto t0 = Clock::now();
      Layout l(g, m);
      double bsec = chrono::duration<double>(Clock::now() - t0).count();
      lbytes[idx] = l.bytes();
      builds[idx] += bsec;
      p.reset();
      Stats tmp;
      check_cpu_pin(cpu);
      double sec = replay<false, false>(m.policy, g, l, p, tmp);
      check_cpu_pin(cpu);
      double err = abs(p.q - ref) / max(1.0, abs(ref));
      assert(err <= 1e-5);
      times[idx].push_back(sec);
    }
  }
  size_t pbytes = 2 * size_t(g.n) * sizeof(Vec<D, float>);
  for (size_t i = 0; i < ms.size(); ++i) {
    auto sorted = times[i];
    sort(sorted.begin(), sorted.end());
    double med = sorted[sorted.size() / 2];
    csv << setprecision(15) << gname << "," << ms[i].name << "," << g.alpha
        << "," << ms[i].k << "," << D << "," << g.seq.size() << ","
        << ops[i].home << "," << ops[i].flush << "," << ops[i].evict << ","
        << ops[i].trav << "," << ops[i].change << "," << ops[i].inspections
        << "," << ops[i].peak_m1 << "," << med << "," << (builds[i] / repeats)
        << "," << lbytes[i] << "," << pbytes;
    for (int r = 0; r < repeats; ++r)
      csv << "," << times[i][r];
    csv << endl;
  }
}

template <int D>
void run_pmu(const Graph &g, const string &gname, int cpu, PmuGroup &pmu,
             ofstream &csv) {
  double ref = compute_ref<D>(g);
  vector<Method> ms = {
      {"static_degen", Static, 0},
      {"ivme_static", Static, 0},
      {"prefix_freq_static", Static, 0},
      {"unbounded_flip", Unlimited, 0},
      {"hf_fifo", Fifo, 2 * g.alpha},
  };
  vector<OpSummary> ops(ms.size());
  for (size_t i = 0; i < ms.size(); ++i)
    ops[i] = count_ops(g, ms[i]);
  Payload<D> p(g.n);
  size_t pbytes = 2 * size_t(g.n) * sizeof(Vec<D, float>);
  for (int r = 1; r <= 3; ++r) {
    for (size_t i = 0; i < ms.size(); ++i) {
      const auto &m = ms[i];
      Layout l(g, m);
      p.reset();
      Stats tmp;
      uint64_t cnt[4] = {0, 0, 0, 0};
      check_cpu_pin(cpu);
      pmu.start();
      double sec = replay<false, false>(m.policy, g, l, p, tmp);
      pmu.stop(cnt);
      check_cpu_pin(cpu);
      double err = abs(p.q - ref) / max(1.0, abs(ref));
      assert(err <= 1e-5);
      double ipc = cnt[0] ? double(cnt[1]) / double(cnt[0]) : 0.0;
      csv << setprecision(15) << gname << "," << m.name << "," << D << "," << r
          << "," << g.n << "," << g.edges.size() << "," << g.seq.size() << ","
          << ops[i].trav << "," << ops[i].change << "," << pbytes << ","
          << l.bytes() << "," << sec << "," << cnt[0] << "," << cnt[1] << ","
          << ipc << "," << cnt[2] << "," << cnt[3] << ","
          << (double(cnt[2]) / g.seq.size()) << ","
          << (ops[i].trav ? double(cnt[2]) / ops[i].trav : 0.0) << endl;
    }
  }
}

static Graph build_synthetic_burst() {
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
  g.train = g.deg;
  mt19937_64 rng2(22602);
  g.seq.clear();
  while (g.seq.size() < 120000) {
    auto [a, b] = g.edges[rng2() % g.edges.size()];
    for (int i = 0; i < 8; ++i)
      g.seq.push_back(a);
  }
  g.recount();
  return g;
}

int main(int argc, char **argv) {
  if (argc != 3 && argc != 4) {
    cerr << "Usage: exp004_vec_extended <out_dir> <cpu> [part2]\n";
    return 1;
  }
  string dir = argv[1];
  int cpu = stoi(argv[2]);
  bool part2_only = (argc == 4 && string(argv[3]) == "part2");
  check_cpu_pin(cpu);

  PmuGroup pmu;
  cerr << "[exp004] PMU user-space counters: " << (pmu.ok ? "ENABLED" : "OFF")
       << endl;

  if (!part2_only) {
    ofstream f_tail(dir + "/tail_latency.csv");
    f_tail << "graph,method,alpha,k,D,updates,peak_m1,bulk_seconds,inst_seconds,"
              "mean_ns,p50_ns,p95_ns,p99_ns,p999_ns,p9999_ns,max_ns,gt_10us,"
              "gt_100us,rel_err\n";

    ofstream f_pol(dir + "/vec_policy_cap.csv");
    f_pol << "graph,method,alpha,k,D,updates,home,flush,evict,traverse,change,"
             "inspections,peak_m1,median_seconds,build_seconds,layout_bytes,"
             "payload_bytes,sec1,sec2,sec3,sec4,sec5\n";

    ofstream f_pmu(dir + "/pmu_counters.csv");
    f_pmu << "graph,method,D,repeat,n,m,updates,traverse,change,payload_bytes,"
             "layout_bytes,seconds,cycles,instructions,ipc,llc_misses,"
             "branch_misses,llc_per_update,llc_per_trav\n";

    for (string name : {"wiki", "super", "askubuntu", "stackoverflow"}) {
      cerr << "[exp004] Loading " << name << "..." << endl;
      Graph g;
      g.file("data/" + name + ".bin", true);
      g.seq.resize(min(g.seq.size(), size_t(2000000)));
      g.recount();

      cerr << "[exp004]   Exp1 Tail Latency (" << name << ") D=64,512" << endl;
      run_tail_latency<64>(g, name, cpu, f_tail);
      run_tail_latency<512>(g, name, cpu, f_tail);

      cerr << "[exp004]   Exp2 Policy & Capacity (" << name << ") D=64,512"
           << endl;
      vector<Method> pol_ms = {
          {"static_degen", Static, 0},
          {"ivme_static", Static, 0},
          {"prefix_freq_static", Static, 0},
          {"unbounded_flip", Unlimited, 0},
          {"hf_fifo_half", Fifo, max(1, g.alpha / 2)},
          {"hf_fifo_a", Fifo, g.alpha},
          {"hf_fifo", Fifo, 2 * g.alpha},
          {"hf_fifo_4a", Fifo, 4 * g.alpha},
          {"hf_mark_ts_a", Mark, g.alpha},
          {"hf_mark_ts", Mark, 2 * g.alpha},
          {"hf_lru_ts_a", Lru, g.alpha},
          {"hf_lru_ts", Lru, 2 * g.alpha},
      };
      run_policy_cap<64>(g, name, cpu, pol_ms, 5, f_pol);
      run_policy_cap<512>(g, name, cpu, pol_ms, 5, f_pol);

      cerr << "[exp004]   Exp3 PMU Counters (" << name << ") D=1,64,512" << endl;
      run_pmu<1>(g, name, cpu, pmu, f_pmu);
      run_pmu<64>(g, name, cpu, pmu, f_pmu);
      run_pmu<512>(g, name, cpu, pmu, f_pmu);
    }
  }

  ofstream f_pmu_app(dir + "/pmu_counters.csv", ios::app);
  ofstream f_mo(dir + "/mathoverflow_vec.csv");
  f_mo << "graph,method,alpha,k,D,updates,home,flush,evict,traverse,change,"
          "inspections,peak_m1,median_seconds,build_seconds,layout_bytes,"
          "payload_bytes,sec1,sec2,sec3,sec4,sec5\n";

  // PMU on synthetic calibration graph (burst) to explain SO underestimation
  {
    cerr << "[exp004]   Exp3 PMU on synthetic burst..." << endl;
    Graph gs = build_synthetic_burst();
    run_pmu<1>(gs, "synthetic_burst", cpu, pmu, f_pmu_app);
    run_pmu<64>(gs, "synthetic_burst", cpu, pmu, f_pmu_app);
    run_pmu<512>(gs, "synthetic_burst", cpu, pmu, f_pmu_app);
  }

  // Exp 6 bonus: MathOverflow across full AVX-512F grid D=1..512
  {
    cerr << "[exp004]   Exp6 MathOverflow AVX-512F full grid..." << endl;
    Graph g;
    g.file("data/mathoverflow.bin", true);
    g.seq.resize(min(g.seq.size(), size_t(2000000)));
    g.recount();
    auto ms = methods(g.alpha);
    vector<Method> mo_ms;
    for (int i : {0, 1, 3, 4, 5, 7, 11})
      mo_ms.push_back(ms[i]);
    mo_ms.push_back({"hf_lru_ts", Lru, 2 * g.alpha});
    run_policy_cap<1>(g, "mathoverflow", cpu, mo_ms, 5, f_mo);
    run_policy_cap<16>(g, "mathoverflow", cpu, mo_ms, 5, f_mo);
    run_policy_cap<64>(g, "mathoverflow", cpu, mo_ms, 5, f_mo);
    run_policy_cap<128>(g, "mathoverflow", cpu, mo_ms, 5, f_mo);
    run_policy_cap<256>(g, "mathoverflow", cpu, mo_ms, 5, f_mo);
    run_policy_cap<512>(g, "mathoverflow", cpu, mo_ms, 5, f_mo);
  }
  cerr << "[exp004] DONE." << endl;
  return 0;
}
