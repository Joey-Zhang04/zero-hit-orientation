// Independent empty-start offline comparator on a six-leaf star.
// A zero bit means the leaf points inward. No charge for the choice of
// initial orientation of a newly inserted lifetime beyond the insertion.
#include "hf_ivm.hpp"
#include <bits/stdc++.h>
using namespace std;
using namespace hf;
int main(int argc, char **argv) {
  assert(argc == 2);
  ofstream f(string(argv[1]) + "/dynamic_opt.csv");
  f << "d,k,seed,steps,checks,churn,recourse,full_switch,evictions,hits,reads,"
       "hit_reads,incoming_reads,work,opt,rhs_num,rhs_den\n";
  for (int d : {1, 2})
    for (int k : {d, d + 1, 5})
      for (int seed = 0; seed < 6; ++seed) {
        Audit a;
        Engine e(7, k, Rule::fifo, a);
        array<Engine::Handle, 6> handle{};
        array<I, 7> val{};
        array<int, 6> weights{-3, -1, 1, 2, 5, -3};
        constexpr int inf = 100000000;
        array<int, 64> cost;
        cost.fill(inf);
        cost[0] = 0;
        int live = 0, home = 0, edits = 0, recourse = 0, full = 0;
        uint64_t uid = 0;
        mt19937 rng(22603 + seed);
        for (int t = 0; t < 1500; ++t) {
          int x = -1, old = live, charge = 0, j = rng() % 6;
          int action = rng() % 10;
          // Warm all leaves, then switch a reverse resident while full.
          if (t < 6) {
            action = 0;
            j = t;
          } else if (t < 12) {
            action = 5;
            j = t - 6;
          } else if (t == 12) {
            action = 2;
            j = 5;
          }
          int bit = 1 << j;
          if (action < 2) {
            if (live & bit) {
              e.erase(handle[j]);
              handle[j] = nullptr;
              live ^= bit;
              home &= ~bit;
            } else {
              handle[j] = e.insert(j, 6, weights[j]);
              live |= bit;
              auto v = e.inspect(handle[j]);
              assert(v.token > uid);
              uid = v.token;
            }
            ++edits;
            charge = 1;
          } else if (action == 2 && (live & bit) &&
                     popcount(unsigned(home ^ bit)) <= d) {
            full += e.reverse_count(6) == k;
            home ^= bit;
            e.switch_home(handle[j]);
            ++recourse;
          } else {
            x = action == 3 ? 6 : j;
            int delta = weights[rng() % 6];
            val[x] += delta;
            e.update(x, delta);
          }
          array<int, 64> next;
          next.fill(inf);
          for (int from = old;; from = (from - 1) & old) {
            if (cost[from] != inf) {
              int out = x < 0 ? 0 : x == 6 ? from : ((old & ~from) & (1 << x));
              for (int to = live;; to = (to - 1) & live) {
                if (popcount(unsigned(to)) <= d) {
                  int change = (from ^ to) & old & live;
                  next[to] =
                      min(next[to], cost[from] + charge +
                                        popcount(unsigned(change | out)));
                }
                if (!to)
                  break;
              }
            }
            if (!from)
              break;
          }
          cost = next;
          I q = 0;
          array<I, 7> sums{};
          for (int r = 0; r < 6; ++r)
            if (handle[r]) {
              auto rec = e.inspect(handle[r]);
              assert(rec.u == ((home >> r & 1) ? 6 : r));
              int tail = rec.reverse ? rec.v : rec.u,
                  head = rec.reverse ? rec.u : rec.v;
              sums[head] += weights[r] * val[tail];
              q += weights[r] * val[r] * val[6];
            }
          e.walk([](auto, auto) {});
          assert(q == e.q);
          for (int r = 0; r < 7; ++r)
            assert(sums[r] == e.sigma(r) && e.degree(r) <= d + k &&
                   e.homes(r) <= d);
          int opt = *min_element(cost.begin(), cost.end());
          I work = a.miss + a.flush + a.evict + edits + recourse;
          int rhs = 2 * (k + 1) * (opt + edits + recourse);
          assert(work * (k + 1 - d) <= rhs);
          if (t == 1499) {
            assert(full > 0 && a.evict > 0);
            f << d << "," << k << "," << 22603 + seed << "," << t + 1 << ","
              << t + 1 << "," << edits << "," << recourse << "," << full << ","
              << a.evict << "," << a.hits << "," << a.reads << ","
              << a.hit_reads << "," << a.incoming << "," << work << "," << opt
              << "," << rhs << "," << k + 1 - d << "\n";
          }
        }
      }
}
