#include "scalar_reference.hpp"
#include <sched.h>

struct Result {
  i64 touches, inspections, evictions;
  int peak;
  vector<double> seconds;
};

int main(int argc, char **argv) {
  if (argc != 3)
    throw runtime_error("Expected output CSV and CPU number");
  int cpu = stoi(argv[2]);
  auto check_cpu = [&]() {
    cpu_set_t mask;
    if (sched_getaffinity(0, sizeof(mask), &mask) != 0 ||
        CPU_COUNT(&mask) != 1 || sched_getcpu() != cpu)
      throw runtime_error("Incorrect CPU affinity");
  };
  check_cpu();
  ofstream out;
  out.exceptions(ios::failbit | ios::badbit);
  out.open(argv[1]);
  out << "graph,method,alpha,k,updates,m1,mean_m1,peak_m1,evictions,inspections,"
         "final_q,median_seconds,seconds1,seconds2,seconds3,seconds4,seconds5\n";
  out << setprecision(16);
  for (string name : {"wiki", "super", "askubuntu", "stackoverflow"}) {
    Graph g;
    g.file("data/" + name + ".bin", true);
    const auto q = reference(g);
    assert(!q.empty() && q.size() < INT_MAX);
    vector<Method> methods;
    vector<Result> stats;
    for (int k : {g.alpha, 2 * g.alpha}) {
      methods.push_back({"hf_fifo", Fifo, k});
      methods.push_back({"hf_mark_ts", Mark, k});
      methods.push_back({"hf_lru_ts", Lru, k});
    }
    for (const auto &m : methods) {
      Layout l(g, m);
      Scalar val(g.n);
      Stats s;
      replay<true>(m.policy, g, l, val, s);
      i64 total = s.home + s.flush + s.evict;
      int peak = *max_element(s.trace.begin(), s.trace.end());
      assert(q == s.q && val.q == q.back());
      assert(accumulate(s.trace.begin(), s.trace.end(), i64(0)) == total);
      assert(s.live <= g.alpha + m.k && peak <= 2*g.alpha + m.k);
      assert(m.policy != Fifo || s.inspections == 0);
      assert(m.policy != Lru || s.inspections == m.k * s.evict);
      assert(m.policy != Mark || (s.inspections >= m.k * s.evict &&
                                 s.inspections <= 2 * m.k * s.evict));
      stats.push_back({total, s.inspections, s.evict, peak, {}});
    }
    mt19937_64 rng(147081);
    vector<int> order(methods.size());
    iota(order.begin(), order.end(), 0);
    for (int r = 1; r <= 5; ++r) {
      shuffle(order.begin(), order.end(), rng);
      cerr << name << " " << r;
      for (int idx : order) {
        const auto &m = methods[idx];
        cerr << " " << m.name << "@" << m.k;
        Layout l(g, m);
        Scalar val(g.n);
        Stats s;
        check_cpu();
        double seconds = replay(m.policy, g, l, val, s);
        check_cpu();
        assert(seconds > 0 && val.q == q.back());
        stats[idx].seconds.push_back(seconds);
      }
      cerr << endl;
    }
    for (size_t i = 0; i < methods.size(); ++i) {
      const auto &m = methods[i];
      const auto &s = stats[i];
      auto sorted = s.seconds;
      sort(sorted.begin(), sorted.end());
      out << name << "," << m.name << "," << g.alpha << "," << m.k << ","
          << q.size() << "," << s.touches << "," << double(s.touches) / q.size()
          << "," << s.peak << "," << s.evictions << "," << s.inspections << ","
          << q.back() << "," << sorted.at(2);
      for (double sec : s.seconds)
        out << "," << sec;
      out << endl;
    }
  }
}
