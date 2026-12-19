// Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT

#include "debug.h"
#include "logging.h"

#include <gtest/gtest.h>

#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <unistd.h>

using namespace amd::debug_agent;

/* log_level is a global, so this only holds while no earlier test has left it
   changed.  Keep it first in this file.  */
TEST (LoggingTest, DefaultLogLevelIsWarning)
{
  EXPECT_EQ (log_level, log_level_t::warning);
}

namespace
{

/* Redirects agent_out () to a temporary file and restores the global log
   level, so that tests do not depend on each other.  */
class LoggingFixture : public ::testing::Test
{
protected:
  void SetUp () override
  {
    saved_level = log_level;

    char path[] = "/tmp/rocm-debug-agent-log-XXXXXX";
    int fd = mkstemp (path);
    ASSERT_NE (fd, -1);
    close (fd);
    log_path = path;

    open_log ();
  }

  void TearDown () override
  {
    agent_out ().close ();
    agent_out ().clear ();
    unlink (log_path.c_str ());
    log_level = saved_level;
  }

  /* (Re)open the log file, discarding what was written so far.  */
  void open_log ()
  {
    agent_out ().close ();
    agent_out ().clear ();
    agent_out ().open (log_path);
    ASSERT_TRUE (agent_out ().is_open ());
  }

  /* Return everything logged since the file was last opened.  */
  std::string read_log ()
  {
    agent_out ().flush ();
    std::ifstream in (log_path);
    std::stringstream contents;
    contents << in.rdbuf ();
    return contents.str ();
  }

  log_level_t saved_level = log_level_t::warning;
  std::string log_path;
};

} /* anonymous namespace */

/* Errors carry both the agent prefix and an "error: " tag.  */
TEST_F (LoggingFixture, ErrorFormat)
{
  log_level = log_level_t::verbose;
  agent_log (log_level_t::error, "something failed");
  EXPECT_EQ (read_log (), "rocm-debug-agent: error: something failed\n");
}

/* Warnings carry the agent prefix and a "warning: " tag.  */
TEST_F (LoggingFixture, WarningFormat)
{
  log_level = log_level_t::verbose;
  agent_log (log_level_t::warning, "be careful");
  EXPECT_EQ (read_log (), "rocm-debug-agent: warning: be careful\n");
}

/* Info and verbose messages have the agent prefix but no level tag.  */
TEST_F (LoggingFixture, InfoAndVerboseHaveNoTag)
{
  log_level = log_level_t::verbose;
  agent_log (log_level_t::info, "an info message");
  agent_log (log_level_t::verbose, "a verbose message");
  EXPECT_EQ (read_log (), "rocm-debug-agent: an info message\n"
                          "rocm-debug-agent: a verbose message\n");
}

/* agent_warning is a shorthand for a warning-level agent_log.  */
TEST_F (LoggingFixture, WarningMacro)
{
  log_level = log_level_t::warning;
  agent_warning ("shorthand %d", 7);
  EXPECT_EQ (read_log (), "rocm-debug-agent: warning: shorthand 7\n");
}

/* A message is written if and only if its level is not above log_level.  */
TEST_F (LoggingFixture, LevelFiltering)
{
  const log_level_t settings[]
    = { log_level_t::none, log_level_t::error, log_level_t::warning,
        log_level_t::info, log_level_t::verbose };
  const log_level_t messages[] = { log_level_t::error, log_level_t::warning,
                                   log_level_t::info, log_level_t::verbose };

  for (log_level_t setting : settings)
    for (log_level_t message : messages)
      {
        SCOPED_TRACE (testing::Message ()
                      << "log_level=" << static_cast<int> (setting)
                      << " message=" << static_cast<int> (message));

        open_log ();
        log_level = setting;
        agent_log (message, "text");

        EXPECT_EQ (!read_log ().empty (), message <= setting);
      }
}

/* printf-style arguments are formatted into the message.  */
TEST_F (LoggingFixture, FormatArguments)
{
  log_level = log_level_t::info;
  agent_log (log_level_t::info, "%d %s 0x%x", 42, "abc", 255);
  EXPECT_EQ (read_log (), "rocm-debug-agent: 42 abc 0xff\n");
}

/* An empty message still gets the prefix and a newline.  */
TEST_F (LoggingFixture, EmptyMessage)
{
  log_level = log_level_t::info;
  agent_log (log_level_t::info, "%s", "");
  EXPECT_EQ (read_log (), "rocm-debug-agent: \n");
}

/* The message length is not limited.  */
TEST_F (LoggingFixture, LongMessage)
{
  const std::string message (5000, 'x');

  log_level = log_level_t::info;
  agent_log (log_level_t::info, "%s", message.c_str ());
  EXPECT_EQ (read_log (), "rocm-debug-agent: " + message + "\n");
}

/* The arguments of a filtered message are not evaluated, and those of a
   written message are evaluated once.  */
TEST_F (LoggingFixture, FilteredArgumentsAreNotEvaluated)
{
  int evaluations = 0;
  auto next = [&evaluations] () { return ++evaluations; };

  log_level = log_level_t::error;
  agent_log (log_level_t::verbose, "%d", next ());
  EXPECT_EQ (evaluations, 0);
  EXPECT_EQ (read_log (), "");

  log_level = log_level_t::verbose;
  agent_log (log_level_t::verbose, "%d", next ());
  EXPECT_EQ (evaluations, 1);
  EXPECT_EQ (read_log (), "rocm-debug-agent: 1\n");
}

/* A passing assertion does nothing.  */
TEST_F (LoggingFixture, PassingAssertIsSilent)
{
  log_level = log_level_t::verbose;
  agent_assert (1 + 1 == 2);
  EXPECT_EQ (read_log (), "");
}

/* Logging while the output stream is not open must not crash.  */
TEST_F (LoggingFixture, LoggingWithClosedStreamIsHarmless)
{
  log_level = log_level_t::verbose;
  agent_out ().close ();

  agent_log (log_level_t::error, "dropped");
  agent_log (log_level_t::verbose, "dropped %d", 1);

  EXPECT_EQ (read_log (), "");
}
