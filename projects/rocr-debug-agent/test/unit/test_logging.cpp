// Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT

#include "debug.h"
#include "logging.h"

#include <gtest/gtest.h>

#include <csignal>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

#include <unistd.h>

using namespace amd::debug_agent;

namespace
{

/* log_level is constant-initialized, so this is its value at program start
   even if a test that runs earlier changes it.  */
const log_level_t initial_log_level = log_level;

/* Point agent_out () at std::cerr's buffer, as start_agent does when no output
   file is given.  */
void
redirect_agent_out_to_stderr ()
{
  agent_out ().copyfmt (std::cerr);
  agent_out ().clear (std::cerr.rdstate ());
  agent_out ().basic_ios<char>::rdbuf (std::cerr.rdbuf ());
}

/* Redirects agent_out () to a temporary file and restores the global log
   level, so that tests do not depend on each other.  */
class LoggingFixture : public ::testing::Test
{
protected:
  void SetUp () override
  {
    saved_level = log_level;

    std::string path = testing::TempDir () + "rocm-debug-agent-log-XXXXXX";
    int fd = mkstemp (path.data ());
    ASSERT_NE (fd, -1);
    close (fd);
    log_path = path;

    ASSERT_NO_FATAL_FAILURE (open_log ());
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

/* The failing paths abort, so they run in a child process.  The threadsafe
   style re-executes the binary instead of forking the running one.  */
class LoggingDeathTest : public ::testing::Test
{
protected:
  void SetUp () override { GTEST_FLAG_SET (death_test_style, "threadsafe"); }
};

} /* anonymous namespace */

/* The program starts with the warning log level.  */
TEST (LoggingTest, DefaultLogLevelIsWarning)
{
  EXPECT_EQ (initial_log_level, log_level_t::warning);
}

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

        ASSERT_NO_FATAL_FAILURE (open_log ());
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

/* A passing assertion evaluates its expression once and writes nothing.  */
TEST_F (LoggingFixture, PassingAssertIsSilent)
{
  int evaluations = 0;

  log_level = log_level_t::verbose;
  agent_assert (++evaluations == 1);
  EXPECT_EQ (evaluations, 1);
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

/* With std::cerr's buffer, as start_agent sets it up, messages go to
   stderr.  */
TEST_F (LoggingFixture, StderrRedirect)
{
  log_level = log_level_t::warning;
  agent_out ().close ();

  testing::internal::CaptureStderr ();
  redirect_agent_out_to_stderr ();
  agent_warning ("to stderr");
  agent_out ().basic_ios<char>::rdbuf (agent_out ().rdbuf ());

  EXPECT_EQ (testing::internal::GetCapturedStderr (),
             "rocm-debug-agent: warning: to stderr\n");
}

/* A failing assertion reports the expression and its location, then
   aborts.  */
TEST_F (LoggingDeathTest, FailingAssertAborts)
{
  [[maybe_unused]] int value = 2;

  EXPECT_EXIT (
    {
      redirect_agent_out_to_stderr ();
      log_level = log_level_t::warning;
      agent_assert (value == 3);
    },
    testing::KilledBySignal (SIGABRT),
    "rocm-debug-agent: error: .*test_logging\\.cpp:[0-9]+: "
    "Assertion `value == 3' failed\\.");
}

/* agent_error writes its message, then aborts.  */
TEST_F (LoggingDeathTest, ErrorAborts)
{
  EXPECT_EXIT (
    {
      redirect_agent_out_to_stderr ();
      log_level = log_level_t::error;
      agent_error ("fatal %d", 7);
    },
    testing::KilledBySignal (SIGABRT), "rocm-debug-agent: error: fatal 7");
}

/* agent_error aborts even when the log level hides its message.  */
TEST_F (LoggingDeathTest, ErrorAbortsAtLevelNone)
{
  EXPECT_EXIT (
    {
      redirect_agent_out_to_stderr ();
      log_level = log_level_t::none;
      agent_error ("fatal %d", 7);
    },
    testing::KilledBySignal (SIGABRT), "^$");
}
