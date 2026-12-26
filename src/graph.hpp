#pragma once
#include <bits/stdc++.h>
using namespace std;
using i64 = int64_t;
using Clock = chrono::steady_clock;
struct Edge {
  int a, b;
};
struct Graph {
  int n = 0, alpha = 0;
  vector<Edge> edges;
  vector<int> home, deg, train, freq, seq;
  void prepare() {
    deg.assign(n, 0);
    for (auto [u, v] : edges) {
      ++deg[u];
      ++deg[v];
    }
    int md = *max_element(deg.begin(), deg.end());
    vector<int> off(n + 1), nb(edges.size() * 2);
    partial_sum(deg.begin(), deg.end(), off.begin() + 1);
    auto cur = off;
    for (auto [u, v] : edges) {
      nb[cur[u]++] = v;
      nb[cur[v]++] = u;
    }
    // Bucket-based exact peeling. Use the probe's LIFO tie rule.
    vector<int> d = deg, prev(n, -1), nxt(n, -1), first(md + 1, -1), rank(n);
    auto add = [&](int u) {
      int &f = first[d[u]];
      prev[u] = -1;
      nxt[u] = f;
      if (f >= 0)
        prev[f] = u;
      f = u;
    };
    auto del = [&](int u) {
      int a = prev[u], b = nxt[u];
      if (a < 0)
        first[d[u]] = b;
      else
        nxt[a] = b;
      if (b >= 0)
        prev[b] = a;
    };
    for (int i = 0; i < n; i++)
      add(i);
    int k = 0;
    alpha = 0;
    for (int i = 0; i < n; i++) {
      while (first[k] < 0)
        k++;
      int u = first[k];
      del(u);
      alpha = max(alpha, k);
      rank[u] = i;
      d[u] = -1;
      for (int j = off[u]; j < off[u + 1]; j++) {
        int v = nb[j];
        if (d[v] < 0)
          continue;
        del(v);
        --d[v];
        add(v);
        k = min(k, d[v]);
      }
    }
    home.clear();
    for (auto [a, b] : edges)
      home.push_back(rank[a] < rank[b] ? a : b);
    recount();
  }
  void recount() {
    freq.assign(n, 0);
    for (int x : seq)
      ++freq[x];
  }
  void file(string path, bool load) {
    auto f = fopen(path.c_str(), load ? "rb" : "wb");
    assert(f);
    auto io = [&](auto *p, size_t len) {
      size_t cnt =
          load ? fread(p, sizeof(*p), len, f) : fwrite(p, sizeof(*p), len, f);
      assert(cnt == len);
    };
    auto array = [&](auto &a) {
      size_t len = a.size();
      io(&len, 1);
      if (load)
        a.resize(len);
      io(a.data(), len);
    };
    io(&n, 1);
    io(&alpha, 1);
    array(edges);
    array(home);
    array(deg);
    array(train);
    array(seq);
    fclose(f);
    if (load)
      recount();
  }
};
