#pragma once
#include "bench.hpp"
// Independent oracle: on each edge cache the smaller-id-by-degree endpoint
// contribution at its partner. Strict ties broken by id, no home data used.
vector<i64> reference(const Graph &g) {
  vector<vector<int>> to(g.n);
  vector<i64> value(g.n), cached(g.n), q;
  for (auto [x, y] : g.edges) {
    if (tie(g.deg[x], x) > tie(g.deg[y], y))
      swap(x, y);
    to[x].push_back(y);
  }
  i64 total = 0;
  for (int x : g.seq) {
    total += cached[x];
    for (int y : to[x]) {
      total += value[y];
      ++cached[y];
    }
    ++value[x];
    q.push_back(total);
  }
  i64 exact = 0;
  for (auto [u, v] : g.edges)
    exact += value[u] * value[v];
  assert(total == exact);
  return q;
}
