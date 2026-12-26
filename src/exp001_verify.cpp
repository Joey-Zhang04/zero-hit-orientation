#include "hf_ivm.hpp"
#include <bits/stdc++.h>
using namespace std;
using namespace hf;
struct Test {
  struct Entry {
    int u, v, w;
    Engine::Handle e;
    uint64_t id;
  };
  int n, k, alpha = 0, peak = 0, checks = 0, ins = 0, del = 0, sw = 0, full = 0;
  Audit obs;
  Engine alg;
  vector<Entry> edges;
  vector<I> value, sum;
  vector<int> home;
  uint64_t serial = 0, t = 0;
  explicit Test(int n, int k, Rule r, int seed = 147081)
      : n(n), k(k), alg(n, k, r, obs, seed), value(n), sum(n), home(n) {}
  void check() {
    ++checks;
    I q = 0;
    fill(sum.begin(), sum.end(), 0);
    for (auto [u, v, w, e, id] : edges) {
      auto a = alg.inspect(e);
      assert(a.u == u && a.v == v && a.token == id && a.w == w);
      q += w * value[u] * value[v];
      sum[a.reverse ? u : v] += w * value[a.reverse ? v : u];
    }
    assert(q == alg.q && alg.records() == edges.size());
    alg.walk([](auto, auto) {});
    for (int i = 0; i < n; ++i) {
      assert(alg.sigma(i) == sum[i] && value[i] == alg.value(i) &&
             home[i] == alg.homes(i));
      assert(alg.degree(i) <= alpha + k);
      peak = max(peak, alg.degree(i));
    }
    assert(obs.peak_m1 <= 2 * alpha + k && obs.peak_m2 <= 3 * alpha + 2 * k);
  }
  void add(int u, int v, int w) {
    auto e = alg.insert(u, v, w);
    ++ins;
    alpha = max(alpha, ++home[u]);
    auto a = alg.inspect(e);
    assert(a.token > serial);
    serial = a.token;
    edges.push_back({u, v, w, e, serial});
    check();
  }
  void remove(int j) {
    --home[edges[j].u];
    alg.erase(edges[j].e);
    edges.erase(edges.begin() + j);
    ++del;
    check();
  }
  void change(int j) {
    auto &x = edges[j];
    int u = x.u, v = x.v;
    full += alg.reverse_count(u) == k || alg.reverse_count(v) == k;
    --home[u];
    alpha = max(alpha, ++home[v]);
    swap(x.u, x.v);
    alg.switch_home(x.e);
    ++sw;
    check();
  }
  void step(int x, int d) {
    value[x] += d;
    alg.update(x, d, ++t);
    check();
  }
  void report(ostream &f, string name) {
    auto &a = obs;
    f << name << "," << k << "," << alpha << "," << peak << "," << checks << ","
      << a.steps << "," << a.hits << "," << a.reads << "," << a.hit_reads << ","
      << a.incoming << "," << a.miss << "," << a.flush << "," << a.evict << ","
      << a.peak_m1 << "," << a.peak_m2 << "," << ins << "," << del << "," << sw
      << "," << full << "," << alg.records() << "," << alg.bytes() << "\n";
  }
};
int main(int argc, char **argv) {
  assert(argc == 2);
  string out = argv[1];
  mt19937 rng(147081);
  ofstream f(out + "/invariants.csv");
  f << "case,k,alpha,live_max,checks,updates,hits,reads,hit_reads,incoming_"
       "reads,home,flush,evict,peak_m1,peak_m2,insert,delete,switch,full_"
       "switch,records,bytes\n";
  int w[] = {-3, -1, 1, 2, 5};
  Test path(3, 1, Rule::mark);
  path.add(0, 1, -3);
  path.add(1, 2, 5);
  path.step(0, 2);
  assert(path.alg.degree(1) == 2);
  path.report(f, "path");
  size_t allocation = 0;
  for (int k : {1, 100000}) {
    Test a(200, k, Rule::fifo);
    for (int i = 0; i < 100; ++i)
      a.add(i, 100 + i, w[i % 5]);
    for (int i = 0; i < 100; ++i)
      for (int j = 0; j < 4; ++j)
        a.step(i, 1);
    assert(a.alg.records() == 100);
    if (k == 1)
      allocation = a.alg.bytes();
    else
      assert(allocation == a.alg.bytes());
    a.report(f, "matching");
  }
  for (auto rule : {Rule::fifo, Rule::random, Rule::mark}) {
    for (int k : {1, 2, 4, 8, 16}) {
      Test a(34, k, rule);
      for (int i = 1; i <= 33; ++i)
        a.add(i, 0, w[i % 5]);
      for (int r = 0; r < 12; ++r) {
        for (int i = 1; i <= 33; ++i) {
          a.step(i, 1);
          a.step(i, -1);
          a.step(i, 2);
        }
        assert(a.alg.degree(0) == k);
        a.step(0, -2);
      }
      a.report(f, "star_" + to_string(int(rule)));
    }
    for (int z = 0; z < 30; ++z) {
      int k = 1 + rng() % 9;
      Test a(24, k, rule);
      for (int i = 0; i < 12; ++i)
        for (int j = 12; j < 24; ++j)
          if (rng() % 3 == 0) {
            if (rng() % 2)
              a.add(i, j, w[rng() % 5]);
            else
              a.add(j, i, w[rng() % 5]);
          }
      for (int i = 0; i < 450; ++i) {
        if (i % 5 == 0) {
          auto e = a.edges.at(rng() % a.edges.size());
          a.step(e.u, 2);
          a.step(e.v, -1);
        } else
          a.step(rng() % 24, w[rng() % 5]);
      }
      a.report(f, "random_" + to_string(int(rule)));
    }
  }
  // Normalize an active edge into a vertex whose reverse queue is full.
  Test c(6, 2, Rule::fifo);
  c.add(0, 3, -3);
  c.add(1, 3, 2);
  c.add(2, 3, -1);
  c.step(0, 1);
  c.step(1, 2);
  assert(c.alg.reverse_count(3) == 2);
  c.change(2);
  assert(c.alg.degree(3) == 3 && c.full == 1);
  c.change(0);
  c.step(3, -1);
  c.report(f, "saturated_switch");
  // Empty start, including deletion of a reverse resident and both
  // directions of a home switch incident to a saturated queue.
  Test b(16, 8, Rule::fifo);
  for (int i = 8; i < 16; ++i) {
    b.add(i, 0, w[i % 5]);
    b.step(i, 1);
  }
  b.remove(0);
  b.add(8, 0, 5);
  b.step(8, -1);
  b.change(0);
  b.change(0);
  b.step(9, 2);
  b.add(1, 8, -1);
  b.step(1, 1);
  b.change(1);
  for (int t = 0; t < 20000; ++t) {
    int action = rng() % 10;
    if (action < 2) {
      int u = rng() % 8, v = 8 + rng() % 8;
      if (none_of(b.edges.begin(), b.edges.end(), [&](auto e) {
            return min(e.u, e.v) == u && max(e.u, e.v) == v;
          }))
        b.add(u, v, w[rng() % 5]);
    } else if (action < 4 && !b.edges.empty())
      b.remove(rng() % b.edges.size());
    else if (action == 4 && !b.edges.empty())
      b.change(rng() % b.edges.size());
    else
      b.step(rng() % 16, w[rng() % 5]);
  }
  assert(b.full > 0);
  // OPT >= insertions+deletions. Count a switch even if direction unchanged.
  I churn = b.ins + b.del,
    work = b.obs.miss + b.obs.flush + b.obs.evict + churn + b.sw;
  assert(b.alpha <= 8 && work <= 18 * (2 * churn + b.sw));
  b.report(f, "dynamic");
  ofstream adv(out + "/adversary.csv");
  adv << "d,policy,trial,phases,cycles,initial_m1,post_m1,opt_total,checks,"
         "hits,reads,hit_reads,incoming_reads,live_max\n";
  for (int d : {2, 4, 8, 16}) {
    const int phases = 32, cycles = d + 2 * phases + 1;
    vector<int> trace, active(d);
    iota(active.begin(), active.end(), 1);
    int absent = d + 1;
    for (int p = 0; p <= phases; ++p) {
      if (p) {
        active.insert(active.begin(), absent);
        absent = active.back();
        active.pop_back();
      }
      for (int i = 0; i < cycles; ++i)
        trace.insert(trace.end(), active.begin(), active.end());
    }
    for (auto rule : {Rule::fifo, Rule::random, Rule::mark})
      for (int trial = 0; trial < (rule == Rule::fifo ? 1 : 96); ++trial) {
        Test a(d + 2, d, rule, 147081 + trial);
        for (int i = 1; i <= d + 1; ++i)
          a.add(i, 0, w[i % 5]);
        int pos = 0;
        I warm = 0;
        for (int x : trace) {
          a.step(x, 1);
          a.step(x, -1);
          if (++pos == cycles * d)
            warm = a.obs.miss + a.obs.evict;
        }
        auto &s = a.obs;
        assert(a.peak == d && warm == d && s.flush == 0 && s.hit_reads == 0 &&
               s.incoming == 0);
        if (rule == Rule::fifo)
          assert(s.evict == d * phases);
        adv << d << "," << int(rule) << "," << trial << "," << phases << ","
            << cycles << "," << warm << "," << s.miss + s.evict - warm << ","
            << d + 2 * phases << "," << a.checks << "," << s.hits << ","
            << s.reads << "," << s.hit_reads << "," << s.incoming << ","
            << a.peak << "\n";
      }
  }
}
