#include "scalar_reference.hpp"
int main(int argc, char **argv) {
  assert(argc == 3);
  Graph g;
  string name = argv[1], out = argv[2];
  g.file("data/" + name + ".bin", true);
  vector<Edge> original;
  for (size_t i = 0; i < g.seq.size(); i += 2)
    original.push_back({g.seq[i], g.seq[i + 1]});
  ofstream csv(out + "/" + name + "_touch.csv"),
      tim(out + "/" + name + "_times.csv"),
      lat(out + "/" + name + "_latency.csv");
  string headers = "p50,p99,p999,p9999,max,gt1000,frac_gt1000";
  csv << "graph,shuffle,method,k,updates,home,flush,eviction,traverse,m1,m2,"
         "zero,live_max,final_q,"
      << headers << "\n";
  tim << "graph,method,repeat,seconds,layout_seconds,layout_bytes,updates\n";
  lat << "graph,method," << headers << "\n";
  for (int seed : {0, 101, 102, 103, 104, 105}) {
    if (seed) {
      auto pairs = original;
      shuffle(pairs.begin(), pairs.end(), mt19937_64(seed));
      size_t j = 0;
      for (auto [x, y] : pairs) {
        g.seq[j++] = x;
        g.seq[j++] = y;
      }
    }
    auto q = reference(g);
    auto ms = methods(g.alpha);
    for (auto m : ms) {
      Layout l(g, m);
      Scalar val(g.n);
      Stats s;
      replay<true>(m.policy, g, l, val, s);
      if (q != s.q)
        throw runtime_error(
            m.name + " parity failed " +
            to_string(mismatch(q.begin(), q.end(), s.q.begin()).first -
                      q.begin()));
      auto t = s.home + s.flush;
      string tail = tails(s.trace);
      assert(accumulate(s.trace.begin(), s.trace.end(), i64(0)) == t + s.evict);
      if (m.k)
        assert(s.live <= g.alpha + m.k && s.trace.back() <= 2 * g.alpha + m.k);
      csv << name << "," << seed << "," << m.name << "," << m.k << ","
          << q.size() << "," << s.home << "," << s.flush << "," << s.evict
          << "," << t << "," << t + s.evict << ","
          << (m.policy == Static ? t : 2 * t + s.evict) << "," << s.zero << ","
          << s.live << "," << val.q << "," << tail << endl;
    }
    if (seed)
      continue;
    for (auto m : ms) {
      Layout l(g, m);
      Scalar val(g.n);
      Stats s;
      replay<false, true>(m.policy, g, l, val, s);
      assert(val.q == q.back());
      lat << name << "," << m.name << "," << tails(s.trace) << endl;
    }
    mt19937_64 order(147081);
    for (int r = 1; r <= 5; ++r) {
      shuffle(ms.begin(), ms.end(), order);
      for (auto m : ms) {
        auto a = Clock::now();
        Layout l(g, m);
        double build = chrono::duration<double>(Clock::now() - a).count();
        Scalar val(g.n);
        Stats s;
        double sec = replay(m.policy, g, l, val, s);
        assert(val.q == q.back());
        tim << setprecision(12) << name << "," << m.name << "," << r << ","
            << sec << "," << build << "," << l.bytes() << "," << q.size()
            << endl;
      }
    }
  }
}
