// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.

#include "utils.h"

#include <gtest/gtest.h>

#include <deque>
#include <string>
#include <vector>

/* Move construction and move assignment of utils::doubly_linked_list_t and
   of its entries.  After a move, the moved-to object owns the elements and
   the moved-from object is left empty (or not inserted).  */

namespace
{

using amd::dbgapi::utils::doubly_linked_list_t;

struct node_t : doubly_linked_list_t<node_t>::entry_type
{
  explicit node_t (int v) : value (v) {}
  node_t (node_t &&) = default;
  node_t &operator= (node_t &&) = default;

  int value;
};

using list_t = doubly_linked_list_t<node_t>;

/* Nodes live in a deque so that their addresses stay stable.  insert ()
   adds at the front, so insert in reverse to get VALUES in order.  */
void
fill (list_t &list, std::deque<node_t> &storage,
      const std::vector<int> &values)
{
  for (auto it = values.rbegin (); it != values.rend (); ++it)
    list.insert (storage.emplace_back (*it));
}

/* Walk the list forwards and backwards, so broken m_prev links are caught
   as well as broken m_next links.  */
std::vector<int>
values_of (list_t &list)
{
  std::vector<int> forward;
  for (auto &n : list)
    forward.push_back (n.value);

  std::vector<int> backward;
  for (auto it = list.end (); it != list.begin ();)
    backward.insert (backward.begin (), (--it)->value);

  /* The first element must link back to this list's head.  remove ()
     writes through that link.  */
  auto before_begin = list.begin ();
  --before_begin;
  EXPECT_TRUE (before_begin == list.end ())
    << "first element does not link back to the head";

  EXPECT_EQ (forward, backward) << "forward and backward walks differ";
  EXPECT_EQ (forward.size (), list.size ()) << "size () does not match";
  return forward;
}

bool
all_inserted (const std::deque<node_t> &nodes, bool expected)
{
  for (auto &n : nodes)
    if (n.is_inserted () != expected)
      return false;
  return true;
}

struct list_move_case_t
{
  std::string description;
  std::vector<int> dst; /* Elements of the destination before the move.  */
  std::vector<int> src; /* Elements of the source before the move.  */
  std::vector<int> expected; /* Elements of the destination after the move.  */
};

const std::vector<list_move_case_t> list_move_cases = {
  { "empty from empty", {}, {}, {} },
  { "empty from one element", {}, { 1 }, { 1 } },
  { "empty from three elements", {}, { 1, 2, 3 }, { 1, 2, 3 } },
  { "two elements from empty", { 7, 8 }, {}, {} },
  { "two elements from three elements", { 7, 8 }, { 1, 2, 3 }, { 1, 2, 3 } },
};

} /* namespace */

TEST (DoublyLinkedList, MoveConstruct)
{
  for (const auto &tc : list_move_cases)
    {
      if (!tc.dst.empty ())
        continue; /* Construction has no prior destination.  */
      SCOPED_TRACE (tc.description);

      std::deque<node_t> src_nodes;
      list_t src;
      fill (src, src_nodes, tc.src);

      list_t dst (std::move (src));

      EXPECT_EQ (values_of (dst), tc.expected);
      EXPECT_TRUE (src.empty ());
      EXPECT_TRUE (values_of (src).empty ());
      EXPECT_TRUE (all_inserted (src_nodes, true));

      /* The moved-from list is still usable.  */
      std::deque<node_t> extra;
      fill (src, extra, { 42 });
      EXPECT_EQ (values_of (src), std::vector<int>{ 42 });
      EXPECT_EQ (values_of (dst), tc.expected);
    }
}

TEST (DoublyLinkedList, MoveAssign)
{
  for (const auto &tc : list_move_cases)
    {
      SCOPED_TRACE (tc.description);

      std::deque<node_t> dst_nodes, src_nodes;
      list_t dst, src;
      fill (dst, dst_nodes, tc.dst);
      fill (src, src_nodes, tc.src);

      list_t &ret = (dst = std::move (src));

      EXPECT_EQ (&ret, &dst);
      EXPECT_EQ (values_of (dst), tc.expected);
      EXPECT_TRUE (src.empty ());
      EXPECT_TRUE (values_of (src).empty ());
      /* The destination's old elements were removed, not left pointing
         at it.  */
      EXPECT_TRUE (all_inserted (dst_nodes, false));
      EXPECT_TRUE (all_inserted (src_nodes, true));

      std::deque<node_t> extra;
      fill (src, extra, { 42 });
      EXPECT_EQ (values_of (src), std::vector<int>{ 42 });
      EXPECT_EQ (values_of (dst), tc.expected);
    }
}

TEST (DoublyLinkedList, MoveAssignSelf)
{
  std::deque<node_t> nodes;
  list_t list;
  fill (list, nodes, { 1, 2, 3 });

  list_t &alias = list;
  list = std::move (alias);

  EXPECT_EQ (values_of (list), (std::vector<int>{ 1, 2, 3 }));
}

namespace
{

struct entry_move_case_t
{
  std::string description;
  std::vector<int> list; /* Elements of the list before the move.  */
  int moved;             /* Value of the source node; -1 if not inserted.  */
  std::vector<int> expected; /* Elements of the list after the move.  */
};

/* The moved-to node gets value 100 + the source's value, so the list
   shows that it now holds the moved-to node in the source's place.  */
const std::vector<entry_move_case_t> entry_move_cases = {
  { "source not inserted", { 1, 2 }, -1, { 1, 2 } },
  { "only element", { 1 }, 1, { 101 } },
  { "first of three", { 1, 2, 3 }, 1, { 101, 2, 3 } },
  { "middle of three", { 1, 2, 3 }, 2, { 1, 102, 3 } },
  { "last of three", { 1, 2, 3 }, 3, { 1, 2, 103 } },
};

node_t *
find (std::deque<node_t> &nodes, int value)
{
  for (auto &n : nodes)
    if (n.value == value)
      return &n;
  return nullptr;
}

} /* namespace */

TEST (DoublyLinkedEntry, MoveConstruct)
{
  for (const auto &tc : entry_move_cases)
    {
      SCOPED_TRACE (tc.description);

      std::deque<node_t> nodes;
      list_t list;
      fill (list, nodes, tc.list);
      node_t loose (-1);
      node_t &src = tc.moved < 0 ? loose : *find (nodes, tc.moved);

      node_t dst (std::move (src));
      dst.value = tc.moved < 0 ? -1 : 100 + tc.moved;

      EXPECT_EQ (values_of (list), tc.expected);
      EXPECT_FALSE (src.is_inserted ());
      EXPECT_EQ (dst.is_inserted (), tc.moved >= 0);
    }
}

TEST (DoublyLinkedEntry, MoveAssign)
{
  for (const auto &tc : entry_move_cases)
    {
      SCOPED_TRACE (tc.description);

      std::deque<node_t> nodes;
      list_t list;
      fill (list, nodes, tc.list);
      node_t loose (-1);
      node_t &src = tc.moved < 0 ? loose : *find (nodes, tc.moved);

      node_t dst (0);
      node_t &ret = (dst = std::move (src));
      dst.value = tc.moved < 0 ? -1 : 100 + tc.moved;

      EXPECT_EQ (&ret, &dst);
      EXPECT_EQ (values_of (list), tc.expected);
      EXPECT_FALSE (src.is_inserted ());
      EXPECT_EQ (dst.is_inserted (), tc.moved >= 0);
    }
}

TEST (DoublyLinkedEntry, MoveAssignSelf)
{
  std::deque<node_t> nodes;
  list_t list;
  fill (list, nodes, { 1, 2, 3 });

  node_t &node = *find (nodes, 2);
  node_t &alias = node;
  node = std::move (alias);

  EXPECT_TRUE (node.is_inserted ());
  EXPECT_EQ (values_of (list), (std::vector<int>{ 1, 2, 3 }));
}
