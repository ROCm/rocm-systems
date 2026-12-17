// Copyright (c) 2025-2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/config/config_loader.h"
#include "rocjitsu/isa/isa_family.h"
#include "util/diagnostic.h"

#include "rocjitsu/kmd/linux/amdgpu_properties.h"
#include "rocjitsu/kmd/linux/cwsr.h"
#include "rocjitsu/vm/amdgpu/pci/gpu_generation_registry.h"

#include "rocjitsu/config/config_common.h"
#include "rocjitsu/config/system_graph.h"
#include "rocjitsu/config/topology_compute_unit.h"
#include "rocjitsu/isa/target_registry.h"
#include "rocjitsu/vm/virtual_machine.h"

#include "rocjitsu/vm/amdgpu/command_processor.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/cu/gws_device.h"
#include "rocjitsu/vm/amdgpu/cu/matrix_coexecution.h"
#include "rocjitsu/vm/amdgpu/cu/shader_engine.h"
#include "rocjitsu/vm/amdgpu/gpu_memory.h"
#include "rocjitsu/vm/amdgpu/hbm_controller.h"
#include "rocjitsu/vm/amdgpu/iod.h"
#include "rocjitsu/vm/amdgpu/l2_cache.h"
#include "rocjitsu/vm/amdgpu/memory_side_cache.h"
#include "rocjitsu/vm/amdgpu/partitioning.h"
#include "rocjitsu/vm/amdgpu/workgroup_processor.h"
#include "rocjitsu/vm/amdgpu/xcd.h"
#include "rocjitsu/vm/soc.h"

#include "flatbuffers/idl.h"
#include "simdojo/sim/exec_mode.h"
#include "simdojo/sim/topology.h"
#include "simulation_config_generated.h"
#include "util/log.h"

#include <algorithm>
#include <cassert>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <cstdlib>
#include <limits>
#include <locale>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace rocjitsu {
namespace config {

util::FailureOr<ExecutionThreadAllocation>
resolve_execution_threads(const ExecutionThreadRequest &request, uint32_t host_threads,
                          uint32_t xcds, std::span<const uint32_t> dispatch_capacities,
                          bool async_supported, std::span<const ExecutionThreadChoice> choices,
                          util::DiagnosticEmitter emit_error, bool clocked) {
  if (!is_valid_async_helper_threads(request.helpers))
    return emit_error.emit() << "async_helper_threads must be -1 or between 0 and "
                             << kMaxAsyncHelperThreads;
  const uint32_t budget = request.budget ? request.budget : std::max(host_threads, 1u);
  xcds = std::max(xcds, 1u);
  if (clocked) {
    const uint32_t cpu_budget =
        request.budget ? request.budget : std::min(budget, kDefaultExecutionThreadCap);
    return ExecutionThreadAllocation{std::min(request.engines ? request.engines : cpu_budget, xcds),
                                     std::vector<uint32_t>(dispatch_capacities.size(), 1), 0};
  }
  auto effective = [&](ExecutionThreadChoice choice) {
    ExecutionThreadAllocation result;
    result.engines = std::min(request.engines ? request.engines : choice.engines, xcds);
    result.helpers = !async_supported       ? 0
                     : request.helpers >= 0 ? static_cast<uint32_t>(request.helpers)
                                            : choice.helpers;
    for (uint32_t capacity : dispatch_capacities) {
      result.dispatch.push_back(
          std::min(request.dispatch ? request.dispatch : choice.dispatch, std::max(capacity, 1u)));
    }
    return result;
  };
  // Keep explicit overrides even when no table entry fits the budget.
  auto result = effective({});
  uint64_t best_cost = 0;
  for (auto choice : choices) {
    if (!choice.engines || !choice.dispatch ||
        choice.helpers > static_cast<uint32_t>(kMaxAsyncHelperThreads))
      return emit_error.emit() << "thread_allocations require num_threads >= 1, "
                                  "cpu_dispatch_threads >= 1 and async_helper_threads <= "
                               << kMaxAsyncHelperThreads;
    auto candidate = effective(choice);
    uint64_t cpu_cost = candidate.engines;
    for (uint32_t width : candidate.dispatch) {
      cpu_cost += width - 1;
    }
    const uint64_t cost = cpu_cost + candidate.helpers;
    if (cost <= budget && cost >= best_cost) {
      result = std::move(candidate);
      best_cost = cost;
    }
  }
  return result;
}

bool configured_async_mma_supported(rocjitsu::IsaFamily arch) {
  return amdgpu::async_mma_policy::supported(arch);
}

std::shared_ptr<amdgpu::matrix_coexecution::ExecutionResources>
make_async_execution_resources(uint32_t helpers) {
  return std::make_shared<amdgpu::matrix_coexecution::ExecutionResources>(helpers);
}

std::vector<uint32_t> resolve_cpu_dispatch_thread_budgets(uint32_t requested_threads,
                                                          uint32_t hardware_threads,
                                                          size_t soc_count,
                                                          uint32_t automatic_thread_cap) {
  if (soc_count == 0) {
    return {};
  }
  if (requested_threads != 0) {
    return std::vector<uint32_t>(soc_count, requested_threads);
  }

  const uint32_t host_width = hardware_threads ? hardware_threads : 1u;
  const uint32_t host_budget = std::min(host_width, std::max(automatic_thread_cap, 1u));
  if (host_budget < soc_count) {
    return std::vector<uint32_t>(soc_count, 1);
  }

  const uint32_t base = static_cast<uint32_t>(host_budget / soc_count);
  const size_t remainder = host_budget % soc_count;
  std::vector<uint32_t> budgets(soc_count, base);
  for (size_t i = 0; i < remainder; ++i) {
    ++budgets[i];
  }
  return budgets;
}

SoC *LoadedConfig::soc() { return dynamic_cast<SoC *>(build_result.root.get()); }

void LoadedConfig::apply_cpu_dispatch_threads() {
  if (execution_threads.dispatch.empty()) {
    override_cpu_dispatch_threads(amdgpu::available_host_threads());
    return;
  }
  if (auto *primary = soc()) {
    primary->set_dispatch_threads(execution_threads.dispatch.front());
  }
  for (size_t i = 0; i < extra_gpu_builds.size(); ++i) {
    if (auto *extra = dynamic_cast<SoC *>(extra_gpu_builds[i].root.get())) {
      extra->set_dispatch_threads(execution_threads.dispatch.at(i + 1));
    }
  }
}

void LoadedConfig::override_cpu_dispatch_threads(uint32_t hardware_threads,
                                                 uint32_t automatic_thread_cap) {
  std::vector<SoC *> socs;
  socs.reserve(extra_gpu_builds.size() + 1);
  if (auto *primary = soc()) {
    socs.push_back(primary);
  }
  if (num_gpus > 1) {
    for (auto &extra : extra_gpu_builds) {
      if (auto *extra_soc = dynamic_cast<SoC *>(extra.root.get())) {
        socs.push_back(extra_soc);
      }
    }
  }

  const uint32_t requested_threads =
      exec_mode == simdojo::ExecMode::FUNCTIONAL ? cpu_dispatch_threads : 1u;
  const auto budgets = resolve_cpu_dispatch_thread_budgets(requested_threads, hardware_threads,
                                                           socs.size(), automatic_thread_cap);
  for (size_t i = 0; i < socs.size(); ++i) {
    socs[i]->set_dispatch_threads(budgets[i]);
  }
}

namespace {

util::FailureOr<StatisticsConfig> statistics_from_fb(const fb::StatisticsConfig *source,
                                                     util::DiagnosticEmitter emit_error) {
  StatisticsConfig result;
  if (!source)
    return result;
  result.enabled = source->enabled();
  result.max_dispatch_scopes = source->max_dispatch_scopes();
  if (result.max_dispatch_scopes == 0)
    return emit_error.emit() << "statistics.max_dispatch_scopes must be positive";
  if (const auto *patterns = source->include()) {
    for (const auto *pattern : *patterns) {
      const std::string value = pattern->str();
      const size_t wildcard = value.find('*');
      if (value.empty() || (wildcard != std::string::npos && wildcard != value.size() - 1))
        return emit_error.emit() << "statistics.include accepts names or trailing-* prefixes";
      result.include.push_back(value);
    }
  }
  if (const auto *scopes = source->scopes()) {
    result.scopes.clear();
    for (const auto *scope : *scopes) {
      const std::string value = scope->str();
      if (value == "component")
        result.scopes.push_back(StatisticsScopeKind::Component);
      else if (value == "dispatch")
        result.scopes.push_back(StatisticsScopeKind::Dispatch);
      else
        return emit_error.emit() << "statistics.scopes accepts component or dispatch";
    }
  }
  if (const auto *output = source->output()) {
    if (output->format())
      result.format = output->format()->str();
    if (output->directory())
      result.directory = output->directory()->str();
  }
  if (result.format != "jsonl" || result.directory.empty())
    return emit_error.emit() << "statistics requires jsonl output and a nonempty directory";
  return result;
}

simdojo::SimulationEngine::Config
engine_config_from_fb(const rocjitsu::fb::SimulationConfig *fb_config) {
  simdojo::SimulationEngine::Config cfg{};
  cfg.max_ticks = fb_config->max_ticks();
  cfg.num_threads = fb_config->num_threads();
  return cfg;
}

simdojo::ExecMode exec_mode_from_fb(const rocjitsu::fb::SimulationConfig *fb_config) {
  return parse_exec_mode(fb_config->exec_mode() ? fb_config->exec_mode()->str() : "");
}

util::FailureOr<uint32_t> config_u32(const std::unordered_map<std::string, std::string> &cfg,
                                     const std::string &key, uint32_t fallback,
                                     util::DiagnosticEmitter emit_error) {
  auto it = cfg.find(key);
  if (it == cfg.end()) {
    return fallback;
  }
  char *end = nullptr;
  errno = 0;
  const unsigned long value = std::strtoul(it->second.c_str(), &end, 10);
  if (end == it->second.c_str() || errno == ERANGE) {
    return emit_error.emit() << key << " must start with a decimal integer in unsigned long range";
  }
  // Preserve stoul's sign/prefix handling and the existing narrowing to uint32_t.
  return static_cast<uint32_t>(value);
}

uint32_t default_sgprs_per_wf(rocjitsu::IsaFamily arch) {
  if (arch == rocjitsu::IsaFamily::Rdna4 || arch == rocjitsu::IsaFamily::Cdna5) {
    return 128;
  }
  return 112;
}

uint32_t default_vgprs_per_wf(rocjitsu::IsaFamily arch) {
  if (arch == rocjitsu::IsaFamily::Cdna5) {
    return 1024;
  }
  return 256;
}

// Link expressions and range names are borrowed from the FlatBuffer during expansion.
using LinkVariables = std::unordered_map<std::string_view, int32_t>;

enum class TokType { NUMBER, IDENT, OP2, OP1, LPAREN, RPAREN, END_TOK };

struct Tok {
  TokType type;
  int32_t num = 0;
  std::string_view str;
  char ch = '\0';
};

class Lexer {
public:
  explicit Lexer(std::string_view e) : e_(e) {}

  util::FailureOr<Tok> next(util::DiagnosticEmitter emit_error) {
    skip();
    if (pos_ >= e_.size()) {
      return Tok{TokType::END_TOK, 0, "", '\0'};
    }
    char c = e_[pos_];
    if (c == '(') {
      ++pos_;
      return Tok{TokType::LPAREN, 0, "", '('};
    }
    if (c == ')') {
      ++pos_;
      return Tok{TokType::RPAREN, 0, "", ')'};
    }
    if (pos_ + 1 < e_.size()) {
      std::string_view s2 = e_.substr(pos_, 2);
      if (s2 == "==" || s2 == "!=" || s2 == "<=" || s2 == ">=" || s2 == "&&" || s2 == "||") {
        pos_ += 2;
        return Tok{TokType::OP2, 0, s2, '\0'};
      }
    }
    if (c == '+' || c == '-' || c == '*' || c == '/' || c == '%' || c == '<' || c == '>') {
      ++pos_;
      return Tok{TokType::OP1, 0, "", c};
    }
    if (std::isdigit(static_cast<unsigned char>(c))) {
      const size_t start = pos_;
      while (pos_ < e_.size() && std::isdigit(static_cast<unsigned char>(e_[pos_]))) {
        ++pos_;
      }
      int32_t v = 0;
      if (std::from_chars(e_.data() + start, e_.data() + pos_, v).ec != std::errc{}) {
        return emit_error.emit() << "Integer literal out of range in: " << e_;
      }
      return Tok{TokType::NUMBER, v, "", '\0'};
    }
    if (std::isalpha(static_cast<unsigned char>(c)) || c == '_') {
      const size_t start = pos_;
      while (pos_ < e_.size() &&
             (std::isalnum(static_cast<unsigned char>(e_[pos_])) || e_[pos_] == '_')) {
        ++pos_;
      }
      return Tok{TokType::IDENT, 0, e_.substr(start, pos_ - start), '\0'};
    }
    return emit_error.emit() << "Bad char in expr: '" << c << "'";
  }

private:
  void skip() {
    while (pos_ < e_.size() && std::isspace(static_cast<unsigned char>(e_[pos_]))) {
      ++pos_;
    }
  }
  std::string_view e_;
  size_t pos_ = 0;
};

class Parser {
public:
  Parser(std::string_view e, const LinkVariables &v, util::DiagnosticEmitter emit_error)
      : lex_(e), vars_(v), e_(e), emit_error_(emit_error) {}
  util::FailureOr<int32_t> run() {
    if (adv().failed()) {
      return util::Result::failure();
    }
    // A bracketed range variable needs only one lookup.
    if (cur_.type == TokType::IDENT && cur_.str.size() == e_.size()) {
      return p_atom();
    }
    auto r = p_or();
    if (r.failed()) {
      return util::Result::failure();
    }
    if (cur_.type != TokType::END_TOK) {
      return emit_error_.emit() << "Extra tokens in: " << e_;
    }
    return r;
  }

private:
  util::Result adv() {
    auto next = lex_.next(emit_error_);
    if (next.failed()) {
      return util::Result::failure();
    }
    cur_ = std::move(next.value());
    return util::Result::success();
  }
  bool is1(char c) { return cur_.type == TokType::OP1 && cur_.ch == c; }
  bool is2(std::string_view s) { return cur_.type == TokType::OP2 && cur_.str == s; }

  util::FailureOr<int32_t> p_or() {
    auto l = p_and();
    if (l.failed()) {
      return util::Result::failure();
    }
    while (is2("||")) {
      if (adv().failed()) {
        return util::Result::failure();
      }
      auto r = p_and();
      if (r.failed()) {
        return util::Result::failure();
      }
      l = (l.value() || r.value()) ? 1 : 0;
    }
    return l;
  }
  util::FailureOr<int32_t> p_and() {
    auto l = p_cmp();
    if (l.failed()) {
      return util::Result::failure();
    }
    while (is2("&&")) {
      if (adv().failed()) {
        return util::Result::failure();
      }
      auto r = p_cmp();
      if (r.failed()) {
        return util::Result::failure();
      }
      l = (l.value() && r.value()) ? 1 : 0;
    }
    return l;
  }
  util::FailureOr<int32_t> p_cmp() {
    auto maybe_l = p_add();
    if (maybe_l.failed()) {
      return util::Result::failure();
    }
    auto l = maybe_l.value();
    auto compare = [&](auto op) -> util::FailureOr<int32_t> {
      if (adv().failed()) {
        return util::Result::failure();
      }
      auto r = p_add();
      if (r.failed()) {
        return util::Result::failure();
      }
      return op(l, r.value()) ? 1 : 0;
    };
    if (is2("==")) {
      return compare([](int32_t lhs, int32_t rhs) { return lhs == rhs; });
    }
    if (is2("!=")) {
      return compare([](int32_t lhs, int32_t rhs) { return lhs != rhs; });
    }
    if (is2("<=")) {
      return compare([](int32_t lhs, int32_t rhs) { return lhs <= rhs; });
    }
    if (is2(">=")) {
      return compare([](int32_t lhs, int32_t rhs) { return lhs >= rhs; });
    }
    if (is1('<')) {
      return compare([](int32_t lhs, int32_t rhs) { return lhs < rhs; });
    }
    if (is1('>')) {
      return compare([](int32_t lhs, int32_t rhs) { return lhs > rhs; });
    }
    return l;
  }
  util::FailureOr<int32_t> p_add() {
    auto maybe_l = p_mul();
    if (maybe_l.failed()) {
      return util::Result::failure();
    }
    auto l = maybe_l.value();
    while (is1('+') || is1('-')) {
      char o = cur_.ch;
      if (adv().failed()) {
        return util::Result::failure();
      }
      auto maybe_r = p_mul();
      if (maybe_r.failed()) {
        return util::Result::failure();
      }
      auto r = maybe_r.value();
      const int64_t result = (o == '+') ? int64_t{l} + r : int64_t{l} - r;
      if (result < std::numeric_limits<int32_t>::min() ||
          result > std::numeric_limits<int32_t>::max()) {
        return emit_error_.emit() << "Arithmetic result out of range in: " << e_;
      }
      l = static_cast<int32_t>(result);
    }
    return l;
  }
  util::FailureOr<int32_t> p_mul() {
    auto maybe_l = p_unary();
    if (maybe_l.failed()) {
      return util::Result::failure();
    }
    auto l = maybe_l.value();
    while (is1('*') || is1('/') || is1('%')) {
      char o = cur_.ch;
      if (adv().failed()) {
        return util::Result::failure();
      }
      auto maybe_r = p_unary();
      if (maybe_r.failed()) {
        return util::Result::failure();
      }
      auto r = maybe_r.value();
      // Division and remainder by zero retain the previous result of 0. Reject
      // INT_MIN / -1 and INT_MIN % -1: both native operations are undefined
      // because the quotient is unrepresentable, even though the remainder is 0.
      if (o == '*') {
        const int64_t result = int64_t{l} * r;
        if (result < std::numeric_limits<int32_t>::min() ||
            result > std::numeric_limits<int32_t>::max()) {
          return emit_error_.emit() << "Arithmetic result out of range in: " << e_;
        }
        l = static_cast<int32_t>(result);
      } else if (l == std::numeric_limits<int32_t>::min() && r == -1) {
        return emit_error_.emit() << "Arithmetic result out of range in: " << e_;
      } else if (o == '/') {
        l = r ? l / r : 0;
      } else {
        l = r ? l % r : 0;
      }
    }
    return l;
  }
  util::FailureOr<int32_t> p_unary() {
    if (is1('-')) {
      if (adv().failed()) {
        return util::Result::failure();
      }
      auto maybe_v = p_atom();
      if (maybe_v.failed()) {
        return util::Result::failure();
      }
      auto v = maybe_v.value();
      if (v == std::numeric_limits<int32_t>::min()) {
        return emit_error_.emit() << "Arithmetic result out of range in: " << e_;
      }
      return -v;
    }
    return p_atom();
  }
  util::FailureOr<int32_t> p_atom() {
    if (cur_.type == TokType::NUMBER) {
      auto v = cur_.num;
      if (adv().failed()) {
        return util::Result::failure();
      }
      return v;
    }
    if (cur_.type == TokType::IDENT) {
      auto it = vars_.find(cur_.str);
      if (it == vars_.end()) {
        return emit_error_.emit() << "Unknown var '" << cur_.str << "' in: " << e_;
      }
      if (adv().failed()) {
        return util::Result::failure();
      }
      return it->second;
    }
    if (cur_.type == TokType::LPAREN) {
      if (adv().failed()) {
        return util::Result::failure();
      }
      auto v = p_or();
      if (v.failed()) {
        return util::Result::failure();
      }
      if (cur_.type != TokType::RPAREN) {
        return emit_error_.emit() << "Missing ')' in: " << e_;
      }
      if (adv().failed()) {
        return util::Result::failure();
      }
      return v;
    }
    return emit_error_.emit() << "Unexpected token in: " << e_;
  }

  Lexer lex_;
  const LinkVariables &vars_;
  std::string_view e_;
  util::DiagnosticEmitter emit_error_;
  Tok cur_;
};

util::FailureOr<int32_t> eval_expr(std::string_view expr, const LinkVariables &vars,
                                   util::DiagnosticEmitter emit_error) {
  Parser p(expr, vars, emit_error);
  return p.run();
}

util::FailureOr<bool> eval_where(std::string_view w, const LinkVariables &vars,
                                 util::DiagnosticEmitter emit_error) {
  if (w.empty()) {
    return true;
  }
  auto value = eval_expr(w, vars, emit_error);
  if (value.failed()) {
    return util::Result::failure();
  }
  return value.value() != 0;
}

util::FailureOr<std::string> subst_vars(std::string_view pat, const LinkVariables &v,
                                        util::DiagnosticEmitter emit_error) {
  std::string r;
  size_t pos = 0;
  while (pos < pat.size()) {
    const size_t open = pat.find('[', pos);
    if (open == std::string_view::npos) {
      r += pat.substr(pos);
      break;
    }
    r += pat.substr(pos, open - pos);
    const size_t close = pat.find(']', open + 1);
    if (close == std::string_view::npos) {
      return emit_error.emit() << "Unmatched '[' in: " << pat;
    }
    const auto expr = pat.substr(open + 1, close - open - 1);
    if (expr.find(':') != std::string_view::npos) {
      r += pat.substr(open, close - open + 1);
    } else {
      auto value = eval_expr(expr, v, emit_error);
      if (value.failed()) {
        return util::Result::failure();
      }
      r += std::to_string(value.value());
    }
    pos = close + 1;
  }
  return r;
}

// Borrow the unexpanded name while counting component copies or constructing
// children. A literal name has no numeric part and contributes one copy.
struct ComponentNames {
  std::string_view prefix;
  std::string_view suffix;
  std::optional<uint32_t> first;
  uint32_t count;

  std::string name(uint32_t index) const {
    std::string result(prefix);
    if (first) {
      result += std::to_string(*first + index);
      result += suffix;
    }
    return result;
  }
};

util::FailureOr<ComponentNames> parse_component_names(std::string_view pat,
                                                      util::DiagnosticEmitter emit_error) {
  // Keep the original ECMAScript grammar, including locale character classes
  // and a single-line suffix. Nonmatching names are literal.
  static const std::locale locale;
  ComponentNames literal{pat, {}, {}, 1};
  const auto open = pat.find('[');
  if (open == pat.npos) {
    return literal;
  }
  const auto prefix = pat.substr(0, open);
  const auto &ctype = std::use_facet<std::ctype<char>>(locale);
  if (!std::ranges::all_of(
          prefix, [&](char c) { return c == '_' || ctype.is(std::ctype_base::alnum, c); })) {
    return literal;
  }
  const char *end = pat.data() + pat.size();
  const char *first = pat.data() + open + 1;
  const char *colon = ctype.scan_not(std::ctype_base::digit, first, end);
  if (colon == first || colon == end || *colon != ':') {
    return literal;
  }
  const char *last = colon + 1;
  const char *close = ctype.scan_not(std::ctype_base::digit, last, end);
  if (close == last || close == end || *close != ']') {
    return literal;
  }
  const std::string_view suffix(close + 1, end);
  if (suffix.find_first_of("\r\n") != suffix.npos) {
    return literal;
  }
  unsigned long parsed_start = 0, parsed_end = 0;
  if (std::from_chars(first, colon, parsed_start).ec != std::errc{} ||
      std::from_chars(last, close, parsed_end).ec != std::errc{}) {
    return emit_error.emit() << "Range bound out of unsigned long range in: " << pat;
  }
  // Preserve the old stoul-to-uint32_t narrowing behavior for component ranges.
  auto range_start = static_cast<uint32_t>(parsed_start);
  auto range_end = static_cast<uint32_t>(parsed_end);
  return ComponentNames{prefix, suffix, range_start,
                        range_end > range_start ? range_end - range_start : 0};
}

util::Result iterate_for(const flatbuffers::Vector<flatbuffers::Offset<fb::ForRange>> *ranges,
                         std::string_view where, util::DiagnosticEmitter emit_error,
                         std::function<util::Result(const LinkVariables &)> fn) {
  if (!ranges || ranges->size() == 0) {
    LinkVariables empty;
    auto condition = eval_where(where, empty, emit_error);
    if (condition.failed()) {
      return util::Result::failure();
    }
    if (condition.value()) {
      return fn(empty);
    }
    return util::Result::success();
  }
  struct R {
    std::string_view name;
    uint32_t lo, hi;
  };
  std::vector<R> rv;
  for (auto *fr : *ranges) {
    rv.push_back({fr->var_name() ? fr->var_name()->string_view() : "", fr->start(), fr->end()});
  }

  LinkVariables vars;
  std::function<util::Result(size_t)> go = [&](size_t d) -> util::Result {
    if (d == rv.size()) {
      auto condition = eval_where(where, vars, emit_error);
      if (condition.failed()) {
        return util::Result::failure();
      }
      if (condition.value()) {
        return fn(vars);
      }
      return util::Result::success();
    }
    for (uint32_t v = rv[d].lo; v < rv[d].hi; ++v) {
      vars[rv[d].name] = static_cast<int32_t>(v);
      if (go(d + 1).failed()) {
        return util::Result::failure();
      }
    }
    vars.erase(rv[d].name);
    return util::Result::success();
  };
  return go(0);
}

util::Result expand_link(const fb::LinkDef *ld, std::vector<simdojo::LinkSpec> &out,
                         util::DiagnosticEmitter emit_error) {
  auto lat = ld->latency();
  auto wt = ld->weight();
  if (ld->pattern() && ld->pattern()->size() > 0) {
    auto p = ld->pattern()->string_view();
    auto ar = p.find(" -> ");
    if (ar == std::string_view::npos) {
      return emit_error.emit() << "Link pattern missing ' -> ': " << p;
    }
    auto sp = p.substr(0, ar), dp = p.substr(ar + 4);
    std::string_view we = ld->where_expr() ? ld->where_expr()->string_view() : "";
    return iterate_for(ld->for_ranges(), we, emit_error,
                       [&](const LinkVariables &v) -> util::Result {
                         auto src = subst_vars(sp, v, emit_error);
                         if (src.failed()) {
                           return util::Result::failure();
                         }
                         auto dst = subst_vars(dp, v, emit_error);
                         if (dst.failed()) {
                           return util::Result::failure();
                         }
                         out.push_back({std::move(src.value()), std::move(dst.value()), lat, wt});
                         return util::Result::success();
                       });
  }
  if (ld->src() && ld->dst()) {
    out.push_back({ld->src()->str(), ld->dst()->str(), lat, wt});
  }
  return util::Result::success();
}

using AsyncResources = std::shared_ptr<amdgpu::matrix_coexecution::ExecutionResources>;
using CfgMap = std::unordered_map<std::string, std::string>;
util::FailureOr<amdgpu::ArithmeticPolicy>
arithmetic_from_config(const CfgMap &cfg, util::DiagnosticEmitter emit_error) {
  auto value = [&](const char *key, const char *fallback) -> std::string_view {
    auto it = cfg.find(key);
    return it == cfg.end() ? std::string_view(fallback) : std::string_view(it->second);
  };
  for (const auto &[key, unused] : cfg) {
    if (key.starts_with("arithmetic_") && key != "arithmetic_semantics") {
      return emit_error.emit() << "Unknown per-CU arithmetic key: " << key;
    }
  }
  return parse_arithmetic_config(value("arithmetic_semantics", "loose"), emit_error,
                                 "arithmetic_semantics");
}

// Host dispatch and GPU image configuration shared by a GPU's component factories.
struct ComponentExecutionConfig {
  uint64_t host_cpu_flags;
  uint32_t image_config;
};

enum class BuildMode { Full, Validate };

util::FailureOr<amdgpu::ComputeUnitCore::Config>
parse_compute_unit_config(const CfgMap &cfg, rocjitsu::IsaFamily arch, rj_code_target_id_t target,
                          const AsyncResources &resources, ComponentExecutionConfig execution,
                          util::DiagnosticEmitter emit_error) {
  amdgpu::ComputeUnitCore::Config cc{};
  cc.arch = arch;
  cc.async_resources = resources;
  cc.target = target;
  auto arithmetic = arithmetic_from_config(cfg, emit_error);
  if (arithmetic.failed()) {
    return util::Result::failure();
  }
  cc.arithmetic = arithmetic.value();
  cc.image_gb_addr_config = execution.image_config;
  cc.host_cpu_flags = execution.host_cpu_flags;
  util::FailureOr<uint32_t> num_wf_slots = config_u32(cfg, "num_wf_slots", 10, emit_error);
  if (num_wf_slots.failed()) {
    return util::Result::failure();
  }
  cc.num_wf_slots = num_wf_slots.value();
  util::FailureOr<uint32_t> sgprs_per_wf =
      config_u32(cfg, "sgprs_per_wf", default_sgprs_per_wf(arch), emit_error);
  if (sgprs_per_wf.failed()) {
    return util::Result::failure();
  }
  cc.sgprs_per_wf = sgprs_per_wf.value();
  util::FailureOr<uint32_t> vgprs_per_wf =
      config_u32(cfg, "vgprs_per_wf", default_vgprs_per_wf(arch), emit_error);
  if (vgprs_per_wf.failed()) {
    return util::Result::failure();
  }
  cc.vgprs_per_wf = vgprs_per_wf.value();
  util::FailureOr<uint32_t> lds_size_kb = config_u32(cfg, "lds_size_kb", 160, emit_error);
  if (lds_size_kb.failed()) {
    return util::Result::failure();
  }
  cc.lds_size_kb = lds_size_kb.value();
  util::FailureOr<uint32_t> gws_wait_limit =
      config_u32(cfg, "gws_wait_limit", cc.gws_wait_limit, emit_error);
  if (gws_wait_limit.failed()) {
    return util::Result::failure();
  }
  cc.gws_wait_limit = gws_wait_limit.value();
  util::FailureOr<uint32_t> functional_quantum = config_u32(
      cfg, "functional_quantum", amdgpu::ComputeUnitCore::kFunctionalQuantum, emit_error);
  if (functional_quantum.failed()) {
    return util::Result::failure();
  }
  cc.functional_quantum = functional_quantum.value();
  if (auto it = cfg.find("memory_wait_diagnostics"); it != cfg.end()) {
    if (it->second == "off") {
      cc.memory_wait_diagnostics = amdgpu::MemoryWaitDiagnostics::Off;
    } else if (it->second == "warn") {
      cc.memory_wait_diagnostics = amdgpu::MemoryWaitDiagnostics::Warn;
    } else {
      return emit_error.emit() << "memory_wait_diagnostics must be warn or off";
    }
  }
  if (auto it = cfg.find("xcnt_diagnostics"); it != cfg.end()) {
    if (it->second == "off") {
      cc.xcnt_diagnostics = amdgpu::MemoryWaitDiagnostics::Off;
    } else if (it->second == "warn") {
      cc.xcnt_diagnostics = amdgpu::MemoryWaitDiagnostics::Warn;
    } else {
      return emit_error.emit() << "xcnt_diagnostics must be warn or off";
    }
  }
  return cc;
}

struct ComponentContext {
  simdojo::ExecMode mode;
  rocjitsu::IsaFamily arch;
  rj_code_target_id_t target;
  amdgpu::GpuMemory *memory;
  const AsyncResources &resources;
  ComponentExecutionConfig execution;
  amdgpu::L2Cache *l2;
};

using ComponentResult = util::FailureOr<std::unique_ptr<simdojo::Component>>;
using FactoryFn = std::function<ComponentResult(const std::string &name, const CfgMap &cfg,
                                                const ComponentContext &context,
                                                util::DiagnosticEmitter emit_error)>;

/// What a factory builds, for queries that read the topology without building it.
enum class ComponentKind : uint8_t {
  Other,
  WorkgroupProcessor, ///< A amdgpu::WorkgroupProcessor.
};

/// A component type's factory and the kind of component it builds.
struct ComponentFactory {
  ComponentFactory() = default;
  template <typename Fn>
  ComponentFactory(Fn fn, ComponentKind kind = ComponentKind::Other)
      : make(std::move(fn)), kind(kind) {}

  FactoryFn make;
  ComponentKind kind = ComponentKind::Other;
};

using FactoryMap = std::unordered_map<std::string, ComponentFactory>;

class ValidatedComputeUnit final : public simdojo::CompositeComponent {
public:
  ValidatedComputeUnit(const std::string &name, amdgpu::ComputeUnitCore::Config config)
      : simdojo::CompositeComponent(name), config_(std::move(config)) {}

  const amdgpu::ComputeUnitCore::Config &config() const { return config_; }

private:
  amdgpu::ComputeUnitCore::Config config_;
};

const FactoryMap &factories(BuildMode build_mode) {
  static const FactoryMap full_factories = [] {
    FactoryMap f;
    f["composite"] = [](const std::string &n, const CfgMap &, const ComponentContext &,
                        util::DiagnosticEmitter) -> ComponentResult {
      auto c = std::make_unique<simdojo::CompositeComponent>(n);
      c->set_weight(0);
      return std::unique_ptr<simdojo::Component>(std::move(c));
    };
    f["soc"] = [](const std::string &n, const CfgMap &, const ComponentContext &ctx,
                  util::DiagnosticEmitter) -> ComponentResult {
      auto soc = std::make_unique<SoC>(n, ctx.memory, ctx.arch);
      soc->set_exec_mode(ctx.mode);
      return std::unique_ptr<simdojo::Component>(std::move(soc));
    };
    f["xcd"] = [](const std::string &n, const CfgMap &, const ComponentContext &ctx,
                  util::DiagnosticEmitter) -> ComponentResult {
      return std::unique_ptr<simdojo::Component>(std::make_unique<amdgpu::Xcd>(n, ctx.mode));
    };
    f["shader_engine"] = [](const std::string &n, const CfgMap &, const ComponentContext &,
                            util::DiagnosticEmitter) -> ComponentResult {
      return std::unique_ptr<simdojo::Component>(std::make_unique<amdgpu::ShaderEngine>(n));
    };
    f["wgp"] = ComponentFactory(
        [](const std::string &n, const CfgMap &, const ComponentContext &,
           util::DiagnosticEmitter) -> ComponentResult {
          return std::unique_ptr<simdojo::Component>(
              std::make_unique<amdgpu::WorkgroupProcessor>(n));
        },
        ComponentKind::WorkgroupProcessor);

    f["gpu_memory"] = [](const std::string &n, const CfgMap &, const ComponentContext &,
                         util::DiagnosticEmitter) -> ComponentResult {
      return std::unique_ptr<simdojo::Component>(std::make_unique<amdgpu::GpuMemory>(n));
    };

    f["iod"] = [](const std::string &n, const CfgMap &cfg, const ComponentContext &ctx,
                  util::DiagnosticEmitter emit_error) -> ComponentResult {
      if (!ctx.memory) {
        return emit_error.emit() << "IOD requires gpu_memory";
      }
      amdgpu::Iod::Config ic{};
      util::FailureOr<uint32_t> num_hbm_stacks = config_u32(cfg, "num_hbm_stacks", 4, emit_error);
      if (num_hbm_stacks.failed()) {
        return util::Result::failure();
      }
      ic.num_hbm_stacks = num_hbm_stacks.value();
      return std::unique_ptr<simdojo::Component>(std::make_unique<amdgpu::Iod>(n, ic, ctx.memory));
    };

    f["l2_cache"] = [](const std::string &n, const CfgMap &, const ComponentContext &ctx,
                       util::DiagnosticEmitter) -> ComponentResult {
      auto l2 = std::make_unique<amdgpu::L2Cache>(n);
      l2->set_backing_memory(ctx.memory);
      l2->set_legacy_maintenance_memory(ctx.memory);
      return std::unique_ptr<simdojo::Component>(std::move(l2));
    };

    f["memory_side_cache"] = [](const std::string &n, const CfgMap &, const ComponentContext &ctx,
                                util::DiagnosticEmitter) -> ComponentResult {
      return std::unique_ptr<simdojo::Component>(std::make_unique<amdgpu::MemorySideCache>(
          n, std::make_shared<amdgpu::DeviceCacheCoherence>(), ctx.memory));
    };

    f["command_processor"] = [](const std::string &n, const CfgMap &, const ComponentContext &ctx,
                                util::DiagnosticEmitter) -> ComponentResult {
      auto cp = std::make_unique<amdgpu::CommandProcessor>(n, ctx.mode);
      cp->configure_for_arch(ctx.arch);
      return std::unique_ptr<simdojo::Component>(std::move(cp));
    };

    f["compute_unit"] = [](const std::string &n, const CfgMap &cfg, const ComponentContext &ctx,
                           util::DiagnosticEmitter emit_error) -> ComponentResult {
      util::FailureOr<amdgpu::ComputeUnitCore::Config> maybe_cu_config = parse_compute_unit_config(
          cfg, ctx.arch, ctx.target, ctx.resources, ctx.execution, emit_error);
      if (maybe_cu_config.failed()) {
        return util::Result::failure();
      }
      auto compute_unit = amdgpu::ComputeUnitCore::create(n, maybe_cu_config.value(), ctx.memory,
                                                          ctx.l2, ctx.mode, emit_error);
      if (!compute_unit) {
        return util::Result::failure();
      }
      return std::unique_ptr<simdojo::Component>(std::move(compute_unit));
    };
    return f;
  }();
  if (build_mode == BuildMode::Full) {
    return full_factories;
  }
  static const FactoryMap validation_factories = [] {
    FactoryMap result = full_factories;
    result["compute_unit"] = [](const std::string &name, const CfgMap &cfg,
                                const ComponentContext &ctx,
                                util::DiagnosticEmitter emit_error) -> ComponentResult {
      auto maybe_cu_config = parse_compute_unit_config(cfg, ctx.arch, ctx.target, ctx.resources,
                                                       ctx.execution, emit_error);
      if (maybe_cu_config.failed()) {
        return util::Result::failure();
      }
      const auto &cu_config = maybe_cu_config.value();
      if (amdgpu::ComputeUnitCore::validate(cu_config, emit_error).failed()) {
        return util::Result::failure();
      }
      // Preserve the parsed CU config and declarative children without execution state.
      return std::unique_ptr<simdojo::Component>(
          std::make_unique<ValidatedComputeUnit>(name, cu_config));
    };
    // Cache nodes have no configuration fields to validate. Keep them as
    // leaves without allocating storage or registering coherence domains.
    auto cache = [](const std::string &name, const auto &...) -> ComponentResult {
      return std::make_unique<simdojo::Component>(name);
    };
    result["l2_cache"] = cache;
    result["memory_side_cache"] = cache;
    return result;
  }();
  return validation_factories;
}

// Validate every explicit CU arithmetic entry before map insertion or launch
// overrides can hide a missing value, an invalid value, or an unknown key.
util::Result validate_cu_arithmetic_entries(const fb::ComponentDef &component,
                                            util::DiagnosticEmitter emit_error) {
  if (!component.type() || component.type()->str() != "compute_unit" || !component.config()) {
    return util::Result::success();
  }
  for (const auto *entry : *component.config()) {
    if (!entry->key()) {
      continue;
    }
    const auto key = entry->key()->str();
    if (!key.starts_with("arithmetic_")) {
      continue;
    }
    if (key != "arithmetic_semantics") {
      return emit_error.emit() << "Unknown per-CU arithmetic key: " << key;
    }
    if (!entry->value()) {
      return emit_error.emit() << "Missing value for arithmetic_semantics";
    }
    if (parse_arithmetic_config(entry->value()->str(), emit_error, "arithmetic_semantics")
            .failed()) {
      return util::Result::failure();
    }
  }
  return util::Result::success();
}

// Validate explicit policies even when the launch override will replace them.
util::Result apply_cu_overrides(CfgMap &cfg, const CfgMap &overrides,
                                util::DiagnosticEmitter emit_error) {
  if (arithmetic_from_config(cfg, emit_error).failed()) {
    return util::Result::failure();
  }
  for (const auto &[key, value] : overrides) {
    if (auto it = cfg.find(key); key != "arithmetic_semantics" && it != cfg.end() &&
                                 it->second != "off" && it->second != "warn") {
      return emit_error.emit() << key << " must be warn or off";
    }
    cfg[key] = value;
  }
  return util::Result::success();
}

// A WGP pairs compute units of its shader engine. Both build modes check its
// declaration, whatever component type built it.
util::Result check_workgroup_processor(const simdojo::Component *parent,
                                       const amdgpu::WorkgroupProcessor &wgp,
                                       const fb::ComponentDef &def,
                                       util::DiagnosticEmitter emit_error) {
  if (!dynamic_cast<const amdgpu::ShaderEngine *>(parent)) {
    return emit_error.emit() << wgp.full_path() << ": a wgp must be a child of a shader_engine";
  }
  size_t num_cus = 0;
  if (def.children()) {
    for (auto *child : *def.children()) {
      auto type = child->type() ? child->type()->str() : "composite";
      if (type != "compute_unit") {
        return emit_error.emit() << wgp.full_path()
                                 << ": a wgp holds only compute_unit children, not " << type;
      }
      auto names = parse_component_names(
          child->name() ? child->name()->string_view() : std::string_view{}, emit_error);
      if (names.failed()) {
        return util::Result::failure();
      }
      num_cus += names.value().count;
    }
  }
  if (num_cus == 0 || num_cus > amdgpu::WorkgroupProcessor::kMaxComputeUnits) {
    return emit_error.emit() << wgp.full_path() << ": a wgp holds one or two compute units, not "
                             << num_cus;
  }
  return util::Result::success();
}

// A CU uses the first L2 beside its shader engine, typically in an XCD, or
// else the first L2 in the shader engine itself, as at the topology root. A
// WGP's compute units share their shader engine's L2.
amdgpu::L2Cache *find_cu_l2(const simdojo::Node *parent) {
  if (dynamic_cast<const amdgpu::WorkgroupProcessor *>(parent)) {
    parent = parent->parent();
  }
  if (!parent) {
    return nullptr;
  }
  const auto first_l2 = [](const simdojo::Node *node) -> amdgpu::L2Cache * {
    const auto *group = dynamic_cast<const simdojo::CompositeComponent *>(node);
    if (!group) {
      return nullptr;
    }
    for (const auto &child : group->children()) {
      if (auto *l2 = dynamic_cast<amdgpu::L2Cache *>(child.get())) {
        return l2;
      }
    }
    return nullptr;
  };
  if (parent->parent()) {
    if (auto *l2 = first_l2(parent->parent())) {
      return l2;
    }
  }
  return first_l2(parent);
}

util::Result
build_children(simdojo::CompositeComponent *parent,
               const flatbuffers::Vector<flatbuffers::Offset<fb::ComponentDef>> *children,
               simdojo::ExecMode mode, rocjitsu::IsaFamily arch, rj_code_target_id_t target,
               amdgpu::GpuMemory *&mem, const AsyncResources &resources,
               ComponentExecutionConfig execution, const CfgMap &cu_overrides, BuildMode build_mode,
               util::DiagnosticEmitter emit_error) {
  if (!children) {
    return util::Result::success();
  }
  for (auto *cd : *children) {
    auto np = cd->name() ? cd->name()->string_view() : std::string_view{};
    auto tp = cd->type() ? cd->type()->str() : "composite";
    if (validate_cu_arithmetic_entries(*cd, emit_error).failed()) {
      return util::Result::failure();
    }
    CfgMap cfg;
    if (cd->config()) {
      for (auto *e : *cd->config()) {
        if (e->key() && e->value()) {
          cfg[e->key()->str()] = e->value()->str();
        }
      }
    }
    if (tp == "compute_unit" && apply_cu_overrides(cfg, cu_overrides, emit_error).failed()) {
      return util::Result::failure();
    }

    auto names = parse_component_names(np, emit_error);
    if (names.failed()) {
      return util::Result::failure();
    }
    // Bind an existing L2 at construction so the CU need not retain a private
    // instruction-coherence domain until the entire topology is assembled.
    auto *l2 = tp == "compute_unit" ? find_cu_l2(parent) : nullptr;
    // A WGP builds the compute units it declares, so a derived WGP can build
    // its own compute unit class. Validation builds only placeholders.
    auto *wgp = dynamic_cast<amdgpu::WorkgroupProcessor *>(parent);
    for (uint32_t index = 0; index < names.value().count; ++index) {
      const auto n = names.value().name(index);
      std::unique_ptr<simdojo::Component> comp;
      if (wgp && tp == "compute_unit" && build_mode == BuildMode::Full) {
        auto cu_config =
            parse_compute_unit_config(cfg, arch, target, resources, execution, emit_error);
        if (cu_config.failed()) {
          return util::Result::failure();
        }
        comp = wgp->make_compute_unit(n, cu_config.value(), mem, l2, mode, emit_error);
        if (!comp) {
          return util::Result::failure();
        }
      } else {
        auto &fmap = factories(build_mode);
        auto it = fmap.find(tp);
        if (it == fmap.end()) {
          return emit_error.emit() << "Unknown type: " << tp;
        }
        auto maybe_comp = it->second.make(
            n, cfg, {mode, arch, target, mem, resources, execution, l2}, emit_error);
        if (maybe_comp.failed()) {
          return util::Result::failure();
        }
        comp = std::move(maybe_comp).value();
        // Topology queries that build nothing take the kind from the table.
        assert((it->second.kind == ComponentKind::WorkgroupProcessor) ==
               (dynamic_cast<amdgpu::WorkgroupProcessor *>(comp.get()) != nullptr));
      }
      auto *raw = comp.get();
      if (auto *gm = dynamic_cast<amdgpu::GpuMemory *>(raw)) {
        mem = gm;
      }
      parent->add_child(std::move(comp));
      if (auto *child_wgp = dynamic_cast<amdgpu::WorkgroupProcessor *>(raw);
          child_wgp && check_workgroup_processor(parent, *child_wgp, *cd, emit_error).failed()) {
        return util::Result::failure();
      }
      if (cd->children() && cd->children()->size() > 0 && raw->is_composite()) {
        if (build_children(static_cast<simdojo::CompositeComponent *>(raw), cd->children(), mode,
                           arch, target, mem, resources, execution, cu_overrides, build_mode,
                           emit_error)
                .failed()) {
          return util::Result::failure();
        }
      }
    }
  }
  return util::Result::success();
}

const amdgpu::ComputeUnitCore::Config *
topology_compute_unit_config(const simdojo::Component *component) {
  if (const auto *cu = dynamic_cast<const amdgpu::ComputeUnitCore *>(component)) {
    return &cu->config();
  }
  if (const auto *cu = dynamic_cast<const ValidatedComputeUnit *>(component)) {
    return &cu->config();
  }
  return nullptr;
}

// Match CP wiring in both build modes, including direct CUs when no SE exists.
template <typename Fn> void for_each_compute_unit(simdojo::CompositeComponent *parent, Fn &&fn) {
  uint32_t shader_engine_id = 0;
  bool found_shader_engine = false;
  for (auto &child : parent->children()) {
    auto *se = dynamic_cast<amdgpu::ShaderEngine *>(child.get());
    if (!se) {
      continue;
    }
    found_shader_engine = true;
    uint32_t cu_index = 0;
    for_each_shader_engine_compute_unit(
        *se, [&](simdojo::Component &cu) { fn(&cu, shader_engine_id, cu_index++); });
    ++shader_engine_id;
  }
  if (!found_shader_engine) {
    uint32_t cu_index = 0;
    if (dynamic_cast<amdgpu::ShaderEngine *>(parent)) {
      // A shader engine at the root also holds the compute units of its WGPs.
      for_each_shader_engine_compute_unit(*parent,
                                          [&](simdojo::Component &cu) { fn(&cu, 0, cu_index++); });
      return;
    }
    for (auto &child : parent->children()) {
      if (topology_compute_unit_config(child.get())) {
        fn(child.get(), 0, cu_index++);
      }
    }
  }
}

/// @brief Reject compute units whose scratch IDs a save record cannot hold.
/// @details The wave word of an @p arch save record keeps each wave's scratch
/// ID in a fixed-width field, so a wave whose ID is wider would restore with
/// another wave's ID. Each CU of a shader engine owns @p ids_per_cu IDs from
/// its index in the engine times @p ids_per_cu, or, with zero, as many as the
/// XCD's largest CU has wave slots, as the command processor lays them out.
/// Both build modes check the declared topology.
util::Result validate_cwsr_scratch_ids(SoC *soc, rocjitsu::IsaFamily arch, uint32_t ids_per_cu,
                                       util::DiagnosticEmitter emit_error) {
  const uint32_t max_id = kmd::cwsr_max_encoded_scratch_id(arch);
  if (max_id == 0 || soc == nullptr) {
    return util::Result::success();
  }
  for (auto *xcd : soc->xcds()) {
    if (!xcd->command_processor()) {
      continue;
    }
    uint32_t ids = ids_per_cu;
    if (ids == 0) {
      for_each_compute_unit(xcd, [&](simdojo::Component *component, uint32_t, uint32_t) {
        ids = std::max(ids, topology_compute_unit_config(component)->num_wf_slots);
      });
    }
    ids = std::max(ids, 1u);
    const simdojo::Component *widest = nullptr;
    uint64_t highest = 0;
    for_each_compute_unit(xcd, [&](simdojo::Component *component, uint32_t, uint32_t cu_index) {
      const uint32_t slots = std::min(ids, topology_compute_unit_config(component)->num_wf_slots);
      const uint64_t end = uint64_t{cu_index} * ids + slots;
      if (widest == nullptr && slots != 0 && end > uint64_t{max_id} + 1) {
        widest = component;
        highest = end - 1;
      }
    });
    if (widest != nullptr) {
      return emit_error.emit()
             << widest->full_path() << " uses scratch IDs up to " << highest
             << ", but a CWSR save record holds scratch IDs up to " << max_id
             << "; lower device.max_slots_scratch_cu or the compute units per shader engine";
    }
  }
  return util::Result::success();
}

/// Assign each CU its physical shader-engine location and fixed scratch IDs.
/// Placement belongs to the hierarchy, not to the device model: providers
/// without a CommandProcessor still execute instructions that read these
/// identities and use per-SE scratch. Each CU owns @p scratch_ids_per_cu IDs,
/// or, with zero, as many as the largest CU it is numbered with has wave
/// slots, the stride a command processor over those CUs lays out.
void set_cu_locations(simdojo::CompositeComponent *root, rocjitsu::IsaFamily arch,
                      uint32_t cus_per_shader_array, uint32_t shader_arrays_per_engine,
                      uint32_t scratch_ids_per_cu) {
  std::vector<simdojo::Component *> all;
  root->collect_components(all);

  // Device geometry can describe a different machine from a custom topology.
  // Keep it unknown unless every SE (including direct-CU groups) agrees.
  const uint64_t expected_cus = uint64_t{cus_per_shader_array} * shader_arrays_per_engine;
  for (auto *comp : all) {
    auto *group = dynamic_cast<simdojo::CompositeComponent *>(comp);
    // A WGP's compute units belong to its shader engine, which counts them.
    if (!group || dynamic_cast<amdgpu::WorkgroupProcessor *>(group)) {
      continue;
    }
    uint64_t num_cus = 0;
    if (dynamic_cast<amdgpu::ShaderEngine *>(group)) {
      for_each_shader_engine_compute_unit(*group, [&](simdojo::Component &) { ++num_cus; });
    } else {
      num_cus =
          std::count_if(group->children().begin(), group->children().end(), [](const auto &child) {
            return dynamic_cast<amdgpu::ComputeUnitCore *>(child.get());
          });
    }
    if ((num_cus || dynamic_cast<amdgpu::ShaderEngine *>(group)) && num_cus != expected_cus) {
      if (cus_per_shader_array) {
        util::Logger::warn("Shader-array geometry mismatch: ", group->full_path(), " has ", num_cus,
                           " compute units; expected ", expected_cus,
                           " from num_shader_arrays_per_engine * num_cu_per_sh. "
                           "Shader-array width remains unknown.");
      }
      cus_per_shader_array = 0;
      break;
    }
  }

  // The hardware WGP of a CU follows from its place in its shader array: on
  // RDNA3 and RDNA4, CUs 2k and 2k+1 of an array share WGP_ID k. On gfx1250
  // one compute unit component models both physical CUs of a WGP and has its
  // own WGP_ID, so a declared WGP there holds one compute unit. Declared WGPs
  // must group compute units the same way, or the geometry would report WGP IDs
  // that contradict them, so it stays unknown and WGP_ID reads are unsupported.
  uint32_t cus_per_hw_wgp = 0;
  if (arch == rocjitsu::IsaFamily::Cdna5) {
    cus_per_hw_wgp = 1;
  } else if (arch == rocjitsu::IsaFamily::Rdna3 || arch == rocjitsu::IsaFamily::Rdna3_5 ||
             arch == rocjitsu::IsaFamily::Rdna4) {
    cus_per_hw_wgp = 2;
  }
  for (auto *comp : all) {
    auto *se = dynamic_cast<amdgpu::ShaderEngine *>(comp);
    if (!cus_per_shader_array || !cus_per_hw_wgp || !se) {
      continue;
    }
    std::vector<const simdojo::Component *> declared;
    for_each_shader_engine_compute_unit(*se, [&](simdojo::Component &cu) {
      declared.push_back(dynamic_cast<const amdgpu::WorkgroupProcessor *>(cu.parent()));
    });
    for (size_t i = 0; i + 1 < declared.size(); ++i) {
      const bool hw_pair = cus_per_hw_wgp == 2 && (i % cus_per_shader_array) % 2 == 0 &&
                           (i + 1) % cus_per_shader_array != 0;
      const bool declared_pair = declared[i] && declared[i] == declared[i + 1];
      if (hw_pair ? declared[i] != declared[i + 1] : declared_pair) {
        util::Logger::warn("WGP geometry mismatch: ", se->full_path(),
                           " declares WGPs that do not pair its compute units as "
                           "num_cu_per_sh places them. Shader-array width remains unknown.");
        cus_per_shader_array = 0;
        break;
      }
    }
  }

  // Number CUs the way the command processor flattens them: per shader
  // engine, or as one engine for a group whose CUs sit directly below it.
  // gfx12 CWSR records identify scratch with a shader engine plus a per-SE
  // scoreboard slot, so a flat CU ordinal is not enough.
  for (auto *comp : all) {
    auto *group = dynamic_cast<simdojo::CompositeComponent *>(comp);
    if (!group || (group != root && dynamic_cast<amdgpu::ShaderEngine *>(group)) ||
        dynamic_cast<amdgpu::WorkgroupProcessor *>(group)) {
      continue;
    }
    uint32_t ids = scratch_ids_per_cu;
    if (ids == 0) {
      for_each_compute_unit(group, [&](simdojo::Component *component, uint32_t, uint32_t) {
        ids = std::max(ids, topology_compute_unit_config(component)->num_wf_slots);
      });
    }
    for_each_compute_unit(
        group, [&](simdojo::Component *component, uint32_t shader_engine_id, uint32_t cu_index) {
          auto *cu = dynamic_cast<amdgpu::ComputeUnitCore *>(component);
          assert(cu && "CU locations require constructed compute units");
          cu->set_shader_engine_location(shader_engine_id, cu_index, cus_per_shader_array,
                                         cus_per_shader_array ? expected_cus : 0);
          cu->set_scratch_slots_per_cu(ids);
        });
  }
}

/// @brief Give each command processor the compute units of its parent and
/// @p scratch_ids_per_cu fixed scratch IDs per CU, as set_cu_locations() lays
/// them out.
void do_wire_cps(simdojo::CompositeComponent *root, uint32_t scratch_ids_per_cu) {
  std::vector<simdojo::Component *> all;
  root->collect_components(all);
  for (auto *comp : all) {
    auto *cp = dynamic_cast<amdgpu::CommandProcessor *>(comp);
    if (!cp)
      continue;
    auto *par = static_cast<simdojo::CompositeComponent *>(cp->parent());
    if (!par)
      continue;
    if (scratch_ids_per_cu != 0) {
      cp->set_scratch_slots_per_cu(scratch_ids_per_cu);
    }
    // Flatten the already located physical CUs into the command processor.
    for_each_compute_unit(par, [&](simdojo::Component *component, uint32_t, uint32_t) {
      auto *cu = dynamic_cast<amdgpu::ComputeUnitCore *>(component);
      assert(cu && "Full-mode CP wiring requires a constructed compute unit");
      cp->add_compute_unit(cu);
    });
    // An XCD registers its L2 and GWS store with its own processor. A processor
    // outside an XCD maintains the L2s of its compute units, and they share one
    // GWS store so ordered-append and GWS operations see one device state.
    if (dynamic_cast<amdgpu::Xcd *>(par)) {
      continue;
    }
    for (auto *cu : cp->compute_units()) {
      if (cu->l2()) {
        cp->add_l2_cache(cu->l2());
      }
    }
    [[maybe_unused]] const util::Result wired =
        cp->set_gws_device(std::make_shared<amdgpu::GwsDevice>());
    assert(wired.succeeded() && "Idle compute units must accept a shared GWS store");
  }
}

/// @brief Register each shader engine's SPI with its parent XCD's command
/// processor. Must be called AFTER CUs are added to SEs (so the lazily
/// created SPI captures the correct CU list).
void wire_spi_to_cp(simdojo::CompositeComponent *root) {
  std::vector<simdojo::Component *> all;
  root->collect_components(all);
  for (auto *comp : all) {
    auto *cp = dynamic_cast<amdgpu::CommandProcessor *>(comp);
    if (!cp) {
      continue;
    }
    auto *par = static_cast<simdojo::CompositeComponent *>(cp->parent());
    if (!par) {
      continue;
    }
    // Match CU registration and leave nested XCDs to their own processors.
    if (auto *se = dynamic_cast<amdgpu::ShaderEngine *>(par)) {
      cp->add_spi(&se->spi());
      continue;
    }
    for (const auto &child : par->children()) {
      if (auto *se = dynamic_cast<amdgpu::ShaderEngine *>(child.get())) {
        cp->add_spi(&se->spi());
      }
    }
  }
}

/// @brief Register a shader engine's compute units, with their declared WGPs,
/// for its SPI, which pairs them within shader arrays of the advertised
/// @p cus_per_shader_array compute units, as the KFD CU mask walks them.
void add_shader_engine_compute_units(amdgpu::ShaderEngine &se, uint32_t cus_per_shader_array) {
  se.set_cus_per_shader_array(cus_per_shader_array);
  for_each_shader_engine_compute_unit(se, [&](simdojo::Component &component) {
    if (auto *cu = dynamic_cast<amdgpu::ComputeUnitCore *>(&component)) {
      se.add_compute_unit(cu, dynamic_cast<const amdgpu::WorkgroupProcessor *>(cu->parent()));
    }
  });
}

void set_cu_l2(simdojo::CompositeComponent *root) {
  std::vector<simdojo::Component *> all;
  root->collect_components(all);
  for (auto *comp : all) {
    auto *cu = dynamic_cast<amdgpu::ComputeUnitCore *>(comp);
    if (!cu) {
      continue;
    }
    // A cache declared after the shader engine is available only now.
    if (auto *l2 = find_cu_l2(cu->parent())) {
      cu->set_l2(l2);
    }
  }
}

util::FailureOr<TopologyBuildResult> build_topology(
    const fb::TopologyDef *topology_def, simdojo::ExecMode mode, rocjitsu::IsaFamily arch,
    rj_code_target_id_t target, const AsyncResources &resources, ComponentExecutionConfig execution,
    uint32_t cus_per_shader_array, uint32_t shader_arrays_per_engine, uint32_t scratch_ids_per_cu,
    const CfgMap &cu_overrides, BuildMode build_mode, util::DiagnosticEmitter emit_error) {
  if (!topology_def || !topology_def->root()) {
    return emit_error.emit() << "TopologyDef missing root ComponentDef";
  }

  TopologyBuildResult result;
  auto *rd = topology_def->root();
  auto rn = rd->name() ? rd->name()->str() : "vm";
  auto rt = rd->type() ? rd->type()->str() : "composite";

  if (validate_cu_arithmetic_entries(*rd, emit_error).failed()) {
    return util::Result::failure();
  }
  CfgMap root_cfg;
  if (rd->config()) {
    for (auto *e : *rd->config()) {
      if (e->key() && e->value()) {
        root_cfg[e->key()->str()] = e->value()->str();
      }
    }
  }
  if (rt == "compute_unit" && apply_cu_overrides(root_cfg, cu_overrides, emit_error).failed()) {
    return util::Result::failure();
  }

  auto &f = factories(build_mode);
  auto it = f.find(rt);
  if (it == f.end()) {
    return emit_error.emit() << "Unknown component type for root: " << rt;
  }
  auto maybe_root_comp = it->second.make(
      rn, root_cfg, {mode, arch, target, nullptr, resources, execution, nullptr}, emit_error);
  if (maybe_root_comp.failed()) {
    return util::Result::failure();
  }
  auto root_comp = std::move(maybe_root_comp).value();
  auto *root = dynamic_cast<simdojo::CompositeComponent *>(root_comp.get());
  if (!root) {
    return emit_error.emit() << "Root component must be a CompositeComponent";
  }
  auto root_owner = std::unique_ptr<simdojo::CompositeComponent>(
      static_cast<simdojo::CompositeComponent *>(root_comp.release()));
  if (auto *wgp = dynamic_cast<amdgpu::WorkgroupProcessor *>(root);
      wgp && check_workgroup_processor(nullptr, *wgp, *rd, emit_error).failed()) {
    return util::Result::failure();
  }

  amdgpu::GpuMemory *mem = nullptr;
  if (build_children(root, rd->children(), mode, arch, target, mem, resources, execution,
                     cu_overrides, build_mode, emit_error)
          .failed()) {
    return util::Result::failure();
  }

  if (!mem) {
    std::vector<simdojo::Component *> all;
    root->collect_components(all);
    for (auto *c : all) {
      if (auto *m = dynamic_cast<amdgpu::GpuMemory *>(c)) {
        mem = m;
        break;
      }
    }
  }
  if (!mem) {
    return emit_error.emit() << "Topology must contain a 'gpu_memory' component";
  }

  {
    std::vector<simdojo::Component *> all;
    root->collect_components(all);
    for (auto *c : all) {
      if (auto *cu = dynamic_cast<amdgpu::ComputeUnitCore *>(c)) {
        cu->set_memory(mem);
      }
    }
  }

  set_cu_l2(root);
  // CU placeholders have no execution topology to wire. Configuration checks
  // must use the declarative topology so both build modes apply them.
  if (build_mode == BuildMode::Full) {
    set_cu_locations(root, arch, cus_per_shader_array, shader_arrays_per_engine,
                     scratch_ids_per_cu);
    do_wire_cps(root, scratch_ids_per_cu);
  }

  if (topology_def->links()) {
    for (auto *ld : *topology_def->links()) {
      if (expand_link(ld, result.link_specs, emit_error).failed()) {
        return util::Result::failure();
      }
    }
  }

  {
    std::vector<simdojo::Component *> all;
    root->collect_components(all);
    auto *soc = dynamic_cast<SoC *>(root);

    // Register every shader engine's compute units once, wherever the topology
    // places the engine, before an XCD or SPI captures them.
    for (auto *c : all) {
      if (auto *se = dynamic_cast<amdgpu::ShaderEngine *>(c)) {
        add_shader_engine_compute_units(*se, cus_per_shader_array);
      }
    }
    for (auto *c : all) {
      if (auto *xcd = dynamic_cast<amdgpu::Xcd *>(c)) {
        result.xcds.push_back(xcd);

        amdgpu::CommandProcessor *xcd_cp = nullptr;
        amdgpu::L2Cache *xcd_l2 = nullptr;
        for (auto &ch : xcd->children()) {
          if (auto *cp = dynamic_cast<amdgpu::CommandProcessor *>(ch.get())) {
            xcd->set_command_processor(cp);
            xcd_cp = cp;
          } else if (auto *l2 = dynamic_cast<amdgpu::L2Cache *>(ch.get())) {
            xcd->set_l2_cache(l2);
            xcd_l2 = l2;
          } else if (auto *se = dynamic_cast<amdgpu::ShaderEngine *>(ch.get())) {
            xcd->add_shader_engine(se);
          }
        }
        // Register the XCD's L2 with its CP so SDMA cache maintenance
        // (flush_gpu_caches/invalidate_gpu_caches) operates on it. The Xcd full
        // constructor wires this, but the config-driven path builds children
        // from the topology and must wire it here.
        if (xcd_cp && xcd_l2) {
          xcd_cp->add_l2_cache(xcd_l2);
        }
        // Share one device-global GWS store across this XCD's CUs now that its
        // shader engines and CUs are attached (see GwsDevice). A standalone XCD
        // (no SoC) keeps this per-XCD store; when a SoC owns the XCD, add_xcd
        // below supersedes it with the one device-wide store shared across every
        // XCD, so a dispatch under XCD fan-out still rendezvouses.
        xcd->wire_gws_to_cus();
        if (soc && soc->add_xcd(xcd, emit_error).failed()) {
          return util::Result::failure();
        }
      } else if (auto *iod = dynamic_cast<amdgpu::Iod *>(c)) {
        if (soc && soc->add_iod(iod, emit_error).failed()) {
          return util::Result::failure();
        }
      }
    }
    result.num_xcds = static_cast<uint32_t>(result.xcds.size());
    if (soc && !soc->set_memory(mem)) {
      return emit_error.emit() << "cannot replace GPU memory while address spaces are active";
    }
  }

  // Wire SPIs after CUs are added to SEs (above), so the lazily created
  // SPI captures the correct CU list.
  wire_spi_to_cp(root);

  result.root = std::move(root_owner);
  result.memory = mem;
  return result;
}

struct ExecutionTopology {
  uint32_t xcds = 0;
  uint32_t dispatch_capacity = 1;
};

/// Whether the loader builds a component of @p type as a WGP, whose compute
/// units for_each_shader_engine_compute_unit() numbers in its shader engine.
bool builds_workgroup_processor(std::string_view type) {
  const FactoryMap &fmap = factories(BuildMode::Validate);
  const auto it = fmap.find(std::string(type));
  return it != fmap.end() && it->second.kind == ComponentKind::WorkgroupProcessor;
}

util::FailureOr<ExecutionTopology> execution_topology(const fb::ComponentDef *root,
                                                      util::DiagnosticEmitter emit_error) {
  auto type = [](const fb::ComponentDef *c) -> std::string_view {
    return c->type() ? c->type()->string_view() : "composite";
  };
  auto checked_capacity = [emit_error](uint64_t n, uint32_t &capacity) -> util::Result {
    if (n > std::numeric_limits<uint32_t>::max()) {
      return emit_error.emit() << "Topology execution capacity exceeds uint32 range";
    }
    capacity = static_cast<uint32_t>(n);
    return util::Result::success();
  };
  auto count = [emit_error](const fb::ComponentDef *c) -> util::FailureOr<uint64_t> {
    auto names = parse_component_names(c->name() ? c->name()->string_view() : std::string_view{},
                                       emit_error);
    if (names.failed()) {
      return util::Result::failure();
    }
    return uint64_t{names.value().count};
  };
  std::unordered_map<std::string_view, bool> wgp_types;
  auto is_wgp = [&](std::string_view member_type) {
    auto [it, inserted] = wgp_types.try_emplace(member_type, false);
    if (inserted) {
      it->second = builds_workgroup_processor(member_type);
    }
    return it->second;
  };
  // A shader engine's compute units, directly or in its WGPs, as
  // for_each_shader_engine_compute_unit() numbers them.
  auto shader_engine_cus = [&](const fb::ComponentDef *se) -> util::FailureOr<uint64_t> {
    uint64_t cus = 0;
    if (!se->children()) {
      return cus;
    }
    for (auto *member : *se->children()) {
      auto member_count = count(member);
      if (member_count.failed()) {
        return util::Result::failure();
      }
      if (type(member) == "compute_unit") {
        cus += member_count.value();
      } else if (member->children() && is_wgp(type(member))) {
        for (auto *cu : *member->children()) {
          if (type(cu) == "compute_unit") {
            auto cu_count = count(cu);
            if (cu_count.failed()) {
              return util::Result::failure();
            }
            cus += member_count.value() * cu_count.value();
          }
        }
      }
    }
    return cus;
  };
  ExecutionTopology result;
  auto visit = [&](auto &&self, const fb::ComponentDef *node, uint64_t copies) -> util::Result {
    if (!copies) {
      return util::Result::success();
    }
    const auto node_type = type(node);
    if (node_type == "xcd" && checked_capacity(result.xcds + copies, result.xcds).failed()) {
      return util::Result::failure();
    }
    // Match build_children: leaf components do not instantiate declared children.
    if (!node->children() || node_type == "gpu_memory" || node_type == "l2_cache" ||
        node_type == "memory_side_cache" || node_type == "command_processor") {
      return util::Result::success();
    }
    bool has_cp = false, has_se = false;
    uint64_t direct_cus = 0, se_cus = 0;
    for (auto *child : *node->children()) {
      auto child_count = count(child);
      if (child_count.failed()) {
        return util::Result::failure();
      }
      const uint64_t n = child_count.value();
      has_cp |= type(child) == "command_processor" && n != 0;
      if (type(child) == "compute_unit") {
        direct_cus += n;
      }
      if (type(child) == "shader_engine" && n) {
        has_se = true;
        auto cus = shader_engine_cus(child);
        if (cus.failed()) {
          return util::Result::failure();
        }
        se_cus += n * cus.value();
      }
      uint32_t child_copies = 0;
      if (checked_capacity(copies * n, child_copies).failed() ||
          self(self, child, child_copies).failed()) {
        return util::Result::failure();
      }
    }
    if (has_cp && !has_se && node_type == "shader_engine") {
      // Match for_each_compute_unit(): a shader engine at the root also
      // flattens the compute units of its WGPs.
      auto cus = shader_engine_cus(node);
      if (cus.failed()) {
        return util::Result::failure();
      }
      direct_cus = cus.value();
    }
    // Match do_wire_cps(): sibling CPs share the same CUs. Each XCD caller can
    // use at most CUs-1 pool workers, but concurrent XCDs share the whole pool.
    // This is maximum demand; fewer engine partitions can leave workers idle.
    if (has_cp) {
      const uint64_t cus = has_se ? se_cus : direct_cus;
      if (cus &&
          checked_capacity(result.dispatch_capacity + copies * (cus - 1), result.dispatch_capacity)
              .failed()) {
        return util::Result::failure();
      }
    }
    return util::Result::success();
  };
  if (root && visit(visit, root, 1).failed()) {
    return util::Result::failure();
  }
  return result;
}

/// Resolve a requested selector against the launch copy as well as the caller.
/// Keeping the two in agreement prevents a daemon or interposer from silently
/// building a different node than a direct C API caller requested.
util::FailureOr<const SystemNode *> selected_node(const fb::SimulationConfig *config,
                                                  const SystemGraph &graph,
                                                  std::string_view requested_node,
                                                  util::DiagnosticEmitter emit_error) {
  const std::string_view configured_node =
      config->local_node() ? config->local_node()->string_view() : std::string_view{};
  if (!requested_node.empty() && !configured_node.empty() && requested_node != configured_node) {
    return emit_error.emit() << "local node argument disagrees with config.local_node";
  }
  return graph.select_node(emit_error, requested_node.empty() ? configured_node : requested_node);
}

util::FailureOr<ExecutionThreadSettings>
execution_thread_settings(const fb::SimulationConfig *config, uint32_t gpus,
                          util::DiagnosticEmitter emit_error) {
  ExecutionThreadSettings settings;
  settings.request = {
      config->cpu_thread_budget(), config->num_threads(),
      flatbuffers::IsFieldPresent(config, fb::SimulationConfig::VT_CPU_DISPATCH_THREADS)
          ? config->cpu_dispatch_threads()
          : 0,
      config->async_helper_threads()};
  if (!config->vm() || !config->vm()->arch() || !config->topology()) {
    return emit_error.emit() << "Thread allocation requires vm.arch and topology";
  }
  settings.arch = parse_arch(config->vm()->arch()->str());
  if (settings.arch == rocjitsu::IsaFamily::Invalid) {
    return emit_error.emit() << "Invalid vm.arch for thread allocation";
  }
  auto topology = execution_topology(config->topology()->root(), emit_error);
  if (topology.failed()) {
    return util::Result::failure();
  }
  const auto &dimensions = topology.value();
  if (uint64_t{dimensions.xcds} * gpus > std::numeric_limits<uint32_t>::max()) {
    return emit_error.emit() << "Total XCD count exceeds uint32 range";
  }
  settings.xcds = dimensions.xcds * gpus;
  if (config->thread_allocations()) {
    for (const auto *choice : *config->thread_allocations()) {
      settings.choices.push_back(
          {choice->num_threads(), choice->cpu_dispatch_threads(), choice->async_helper_threads()});
    }
  }
  settings.dispatch_capacities.assign(gpus, dimensions.dispatch_capacity);
  settings.async_supported = configured_async_mma_supported(settings.arch);
  settings.clocked = exec_mode_from_fb(config) == simdojo::ExecMode::CLOCKED;
  return settings;
}

util::FailureOr<LoadedConfig>
build_from_fb(const rocjitsu::fb::SimulationConfig *fb_config, uint32_t host_threads,
              std::string_view node_id, util::DiagnosticEmitter emit_error,
              BuildMode build_mode = BuildMode::Full,
              std::optional<std::shared_ptr<amdgpu::matrix_coexecution::ExecutionResources>>
                  async_resources_override = std::nullopt) {
  CfgMap cu_overrides;
  if (const auto *policy = fb_config->arithmetic()) {
    // Validate even when the topology contains no CUs, using this API's failure channel.
    if (arithmetic_from_fb(policy, emit_error).failed()) {
      return util::Result::failure();
    }
    cu_overrides["arithmetic_semantics"] =
        policy->semantics() ? policy->semantics()->str() : "loose";
  }
  if (const auto *setting = fb_config->wait_checking()) {
    const auto mode = parse_wait_checking(setting->string_view());
    if (!mode) {
      return emit_error.emit() << "wait_checking must be on, off, or all";
    }
    cu_overrides["memory_wait_diagnostics"] = *mode == WaitChecking::Off ? "off" : "warn";
    cu_overrides["xcnt_diagnostics"] = *mode == WaitChecking::All ? "warn" : "off";
  }
  LoadedConfig result;
  auto selected_cpu = host_cpu_override_from_fb(*fb_config, emit_error);
  if (selected_cpu.failed()) {
    return util::Result::failure();
  }
  if (selected_cpu.value()) {
    result.host_cpu_flags = *selected_cpu.value();
  } else if (build_mode == BuildMode::Full) {
    result.host_cpu_flags = resolve_host_cpu_flags();
  }
  auto statistics = statistics_from_fb(fb_config->statistics(), emit_error);
  if (statistics.failed())
    return util::Result::failure();
  result.statistics = std::move(statistics).value();
  auto system_graph = system_graph_from_fb(fb_config, emit_error);
  if (system_graph.failed()) {
    return util::Result::failure();
  }
  result.system_graph = std::move(system_graph.value());
  auto selection = selected_node(fb_config, result.system_graph, node_id, emit_error);
  if (selection.failed()) {
    return util::Result::failure();
  }
  const SystemNode &node = *selection.value();
  result.local_node_id = node.id;
  for (uint32_t ordinal = 0; ordinal < node.gpus.size(); ++ordinal) {
    result.global_to_local_ordinals.emplace(node.gpus[ordinal].id, ordinal);
  }
  const bool manifest = result.system_graph.explicit_manifest;
  result.engine_config = engine_config_from_fb(fb_config);
  result.exec_mode = exec_mode_from_fb(fb_config);
  result.cpu_dispatch_threads =
      flatbuffers::IsFieldPresent(fb_config, fb::SimulationConfig::VT_CPU_DISPATCH_THREADS)
          ? fb_config->cpu_dispatch_threads()
          : 0;
  result.cpu_thread_budget = fb_config->cpu_thread_budget();
  result.async_helper_threads = fb_config->async_helper_threads();
  result.requested_engine_threads = result.engine_config.num_threads;

  rocjitsu::IsaFamily arch = rocjitsu::IsaFamily::Invalid;
  if (fb_config->vm() && fb_config->vm()->arch()) {
    arch = parse_arch(fb_config->vm()->arch()->str());
  }
  if (arch == rocjitsu::IsaFamily::Invalid) {
    return emit_error.emit() << "Missing or invalid 'arch' in vm configuration";
  }

  const IsaTargetRegistry &registry = default_isa_target_registry();
  const IsaTargetDescriptor *architecture = registry.find(arch);
  const IsaTargetBinding *target = nullptr;
  if (fb_config->vm()->target() && !fb_config->vm()->target()->str().empty()) {
    const std::string target_name = fb_config->vm()->target()->str();
    target = registry.find_target_by_code_object_id(target_name);
    if (target == nullptr) {
      return emit_error.emit() << "Missing or invalid 'target' in vm configuration: "
                               << target_name;
    }
  } else if (architecture != nullptr &&
             architecture->default_target != ROCJITSU_CODE_TARGET_INVALID) {
    target = registry.find_default_target(*architecture);
    if (target == nullptr) {
      return emit_error.emit() << "selected architecture has no concrete default target";
    }
  }
  const IsaTargetDescriptor *target_architecture = nullptr;
  if (target != nullptr) {
    target_architecture = registry.find(target->public_id);
    if (target_architecture == nullptr || target_architecture->family != arch) {
      return emit_error.emit() << "vm target does not belong to the selected architecture";
    }
    result.target = target->public_id;
  }

  // Extract KFD device identity before topology construction so target/version
  // mismatches fail before any simulator components are exposed.
  result.device = node.gpus.front().device;
  if (manifest) {
    result.num_gpus = static_cast<uint32_t>(node.gpus.size());
    result.devices.reserve(node.gpus.size());
    for (const auto &gpu : node.gpus) {
      auto device = gpu.device;
      if (device.present) {
        (void)resolve_gpu_generation_topology(device);
      }
      result.devices.push_back(std::move(device));
    }
    result.device = result.devices.front();
  } else if (result.device.present) {
    (void)resolve_gpu_generation_topology(result.device);
  }
  if (target != nullptr && target->gfx_target_version != 0 && result.device.present &&
      result.device.gfx_target_version != 0 &&
      result.device.gfx_target_version != target->gfx_target_version) {
    return emit_error.emit() << "vm target does not match device.gfx_target_version";
  }
  if (target != nullptr &&
      (!target->capabilities.execution_implemented || target_architecture == nullptr ||
       !target_architecture->supports_execution)) {
    return emit_error.emit() << "selected GPU target does not implement simulator execution";
  }

  auto *topo_def = fb_config->topology();
  if (!topo_def) {
    return emit_error.emit() << "Config missing 'topology' section";
  }

  // Legacy configs without device identity project one GPU even if num_gpus
  // requests replication. Keep the built SoCs and the reported count aligned.
  result.num_gpus = static_cast<uint32_t>(node.gpus.size());
  // The node projection is fixed before accounting for engines, dispatch pools,
  // async helpers, or any simulator components.
  auto maybe_thread_settings =
      execution_thread_settings(fb_config, static_cast<uint32_t>(node.gpus.size()), emit_error);
  if (maybe_thread_settings.failed()) {
    return util::Result::failure();
  }
  const auto &thread_settings = maybe_thread_settings.value();
  result.thread_allocations = thread_settings.choices;
  util::FailureOr<ExecutionThreadAllocation> allocation =
      thread_settings.resolve(host_threads, emit_error);
  if (allocation.failed()) {
    return util::Result::failure();
  }
  result.execution_threads = std::move(allocation).value();
  if (!result.engine_config.num_threads) {
    result.engine_config.num_threads = result.execution_threads.engines;
  }
  if (async_resources_override) {
    result.async_resources = std::move(*async_resources_override);
    result.execution_threads.helpers =
        result.async_resources ? result.async_resources->helpers() : 0;
    result.async_helper_threads = static_cast<int32_t>(result.execution_threads.helpers);
  } else {
    result.async_resources = make_async_execution_resources(result.execution_threads.helpers);
  }
  const auto image_config_for_device = [arch](const KfdDeviceConfig &device) {
    return device.present ? kmd::gb_addr_config_for_gfx_target_version(device.gfx_target_version)
                          : kmd::gb_addr_config_for_arch(arch);
  };
  // Every compute unit owns the device's scratch IDs, with or without a
  // command processor over it. Without a device, each owns as many as the
  // largest compute unit numbered with it has wave slots.
  const uint32_t device_scratch_ids_per_cu =
      result.device.present ? std::max(result.device.max_slots_scratch_cu, 1u) : 0u;
  auto primary_build =
      build_topology(topo_def, result.exec_mode, arch, result.target, result.async_resources,
                     {result.host_cpu_flags, image_config_for_device(result.device)},
                     result.device.num_cu_per_sh, result.device.num_shader_arrays_per_engine,
                     device_scratch_ids_per_cu, cu_overrides, build_mode, emit_error);
  if (primary_build.failed()) {
    return util::Result::failure();
  }
  result.build_result = std::move(primary_build.value());
  if (manifest && result.soc() == nullptr) {
    return emit_error.emit() << "system topology root must be an SoC";
  }
  // The CWSR capacity uses device fields for LDS and wave slots, while wave
  // admission uses each CU's configured limits. Reject a producer that could
  // exceed its advertised save area (or the LDS field in the save record).
  if (result.soc() && kmd::cwsr_layout_modelled(arch)) {
    auto validate_cwsr = [&](const KfdDeviceConfig &device) -> const char * {
      // Partial device identities do not publish a modelled CWSR area.
      if (!device.present || !kmd::cwsr_capacity_eligible_device(device, arch)) {
        return nullptr;
      }
      const uint64_t advertised_lds = uint64_t{device.lds_size_kb} * 1024;
      if (advertised_lds > kmd::cwsr_max_encoded_lds_bytes(arch)) {
        return "CWSR advertised LDS capacity exceeds the save record field";
      }
      const auto limits = kmd::cwsr_producer_limits_for_device(device, result.soc()->num_xcds());
      if (limits.cus_per_xcc == 0) {
        return "CWSR advertised CU wave capacity is invalid";
      }
      bool cu_exceeds_advertised = false;
      bool cu_count_exceeds_advertised = false;
      bool wave_slots_exceed_advertised = false;
      for (auto *xcd : result.soc()->xcds()) {
        if (!xcd->command_processor()) {
          continue;
        }
        uint64_t cu_count = 0;
        uint64_t wave_slots = 0;
        for_each_compute_unit(xcd, [&](simdojo::Component *component, uint32_t, uint32_t) {
          ++cu_count;
          const auto &cu_config = *topology_compute_unit_config(component);
          if (uint64_t{cu_config.lds_size_kb} * 1024 > advertised_lds) {
            cu_exceeds_advertised = true;
          }
          if (cu_config.num_wf_slots > limits.waves_per_xcc - wave_slots) {
            wave_slots_exceed_advertised = true;
          } else {
            wave_slots += cu_config.num_wf_slots;
          }
        });
        // Capacity reserves LDS per CU even if the total wave slots still fit.
        cu_count_exceeds_advertised |= cu_count > limits.cus_per_xcc;
      }
      if (cu_exceeds_advertised) {
        return "CWSR CU LDS capacity exceeds advertised device LDS capacity";
      }
      if (cu_count_exceeds_advertised) {
        return "CWSR CU count exceeds advertised device CU capacity";
      }
      return wave_slots_exceed_advertised
                 ? "CWSR CU wave slots exceed advertised device wave capacity"
                 : nullptr;
    };
    if (manifest) {
      for (const auto &device : result.devices) {
        if (const char *error = validate_cwsr(device)) {
          return emit_error.emit() << error;
        }
      }
    } else if (const char *error = validate_cwsr(result.device)) {
      return emit_error.emit() << error;
    }
  }
  if (validate_cwsr_scratch_ids(result.soc(), arch, device_scratch_ids_per_cu, emit_error)
          .failed()) {
    return util::Result::failure();
  }

  // A config that describes no bus still yields usable defaults, so front ends
  // that attach the GPU to a VMM work without every config being updated.
  if (fb_config->vm() && fb_config->vm()->gpu()) {
    result.pci = pci_device_from_fb(fb_config->vm()->gpu()->pci());
  }

  auto dbt_guest = dbt_guest_from_fb(fb_config->dbt_guest(), emit_error);
  if (dbt_guest.failed()) {
    return util::Result::failure();
  }
  result.dbt_guest = std::move(dbt_guest.value());
  result.dbt_guest.host_cpu_flags = selected_cpu.value();

  if (result.num_gpus > 1 && result.device.present) {
    if (!manifest) {
      result.devices.resize(result.num_gpus);
      for (uint32_t i = 0; i < result.num_gpus; ++i) {
        result.devices[i] = result.device;
        result.devices[i].gpu_id = result.device.gpu_id + i;
        result.devices[i].location_id = 0x0300 + (i << 8);
        result.devices[i].drm_render_minor = 128 + i;
        result.devices[i].unique_id = result.device.unique_id + i;
      }
    }
    for (uint32_t i = 1; i < result.num_gpus; ++i) {
      auto extra_build =
          build_topology(topo_def, result.exec_mode, arch, result.target, result.async_resources,
                         {result.host_cpu_flags, image_config_for_device(result.devices[i])},
                         result.device.num_cu_per_sh, result.device.num_shader_arrays_per_engine,
                         device_scratch_ids_per_cu, cu_overrides, build_mode, emit_error);
      if (extra_build.failed()) {
        return util::Result::failure();
      }
      result.extra_gpu_builds.push_back(std::move(extra_build.value()));
    }
  }

  return result;
}

template <typename Callback>
auto with_config_json(const std::string &json, const std::string &schema_text,
                      util::DiagnosticEmitter emit_error, Callback callback) {
  return with_parsed_simulation_config_json(
      json, schema_text, emit_error, [&](const fb::SimulationConfig *config) {
        if (config->arithmetic() &&
            validate_arithmetic_config_json(json, schema_text, emit_error).failed()) {
          return decltype(callback(config))(util::Result::failure());
        }
        if (config->statistics() &&
            (validate_statistics_config_json(json, schema_text, emit_error).failed() ||
             statistics_from_fb(config->statistics(), emit_error).failed())) {
          return decltype(callback(config))(util::Result::failure());
        }
        if (config->system() &&
            validate_system_config_json(json, schema_text, emit_error).failed()) {
          return decltype(callback(config))(util::Result::failure());
        }
        return callback(config);
      });
}

} // namespace

simdojo::ExecMode parse_exec_mode(const std::string &mode_str) {
  return mode_str == "clocked" ? simdojo::ExecMode::CLOCKED : simdojo::ExecMode::FUNCTIONAL;
}

rocjitsu::IsaFamily parse_arch(const std::string &arch_str) {
  // \NPI new ISA family: add its "arch" string here and in arch_to_string().
  if (arch_str == "cdna1") {
    return rocjitsu::IsaFamily::Cdna1;
  }
  if (arch_str == "cdna2") {
    return rocjitsu::IsaFamily::Cdna2;
  }
  if (arch_str == "cdna3") {
    return rocjitsu::IsaFamily::Cdna3;
  }
  if (arch_str == "cdna4") {
    return rocjitsu::IsaFamily::Cdna4;
  }
  if (arch_str == "rdna1") {
    return rocjitsu::IsaFamily::Rdna1;
  }
  if (arch_str == "rdna2") {
    return rocjitsu::IsaFamily::Rdna2;
  }
  if (arch_str == "rdna3") {
    return rocjitsu::IsaFamily::Rdna3;
  }
  if (arch_str == "rdna3_5" || arch_str == "rdna3.5") {
    return rocjitsu::IsaFamily::Rdna3_5;
  }
  if (arch_str == "rdna4") {
    return rocjitsu::IsaFamily::Rdna4;
  }
  if (arch_str == "cdna5") {
    return rocjitsu::IsaFamily::Cdna5;
  }
  if (arch_str == "rv32i") {
    return rocjitsu::IsaFamily::Rv32i;
  }
  if (arch_str == "rv64i") {
    return rocjitsu::IsaFamily::Rv64i;
  }
  return rocjitsu::IsaFamily::Invalid;
}

const char *arch_to_string(rocjitsu::IsaFamily arch) {
  switch (arch) {
  case rocjitsu::IsaFamily::Cdna1:
    return "cdna1";
  case rocjitsu::IsaFamily::Cdna2:
    return "cdna2";
  case rocjitsu::IsaFamily::Cdna3:
    return "cdna3";
  case rocjitsu::IsaFamily::Cdna4:
    return "cdna4";
  case rocjitsu::IsaFamily::Rdna1:
    return "rdna1";
  case rocjitsu::IsaFamily::Rdna2:
    return "rdna2";
  case rocjitsu::IsaFamily::Rdna3:
    return "rdna3";
  case rocjitsu::IsaFamily::Rdna3_5:
    return "rdna3_5";
  case rocjitsu::IsaFamily::Rdna4:
    return "rdna4";
  case rocjitsu::IsaFamily::Cdna5:
    return "cdna5";
  case rocjitsu::IsaFamily::Rv32i:
    return "rv32i";
  case rocjitsu::IsaFamily::Rv64i:
    return "rv64i";
  default:
    return "invalid";
  }
}

util::FailureOr<DeviceIdentityConfig> load_device_identity(const std::string &json_path,
                                                           const std::string &schema_text,
                                                           util::DiagnosticEmitter emit_error) {
  auto json = read_config_file(json_path, emit_error);
  if (json.failed()) {
    return util::Result::failure();
  }
  return with_parsed_simulation_config_json(
      json.value(), schema_text, emit_error,
      [emit_error](const fb::SimulationConfig *config) -> util::FailureOr<DeviceIdentityConfig> {
        if (config->system()) {
          return emit_error.emit() << "system device identity requires a selected local node";
        }
        DeviceIdentityConfig identity;
        if (config->vm() == nullptr || config->vm()->gpu() == nullptr) {
          return identity;
        }
        auto device =
            kfd_device_from_fb(config->vm()->gpu()->device(), "vm.gpu.device", emit_error);
        if (device.failed()) {
          return util::Result::failure();
        }
        identity.device = std::move(device.value());
        if (identity.device.present) {
          (void)resolve_gpu_generation_topology(identity.device);
        }
        identity.pci = pci_device_from_fb(config->vm()->gpu()->pci());
        return identity;
      });
}

util::FailureOr<NodeDeviceIdentityConfig>
load_node_device_identity_from_string(const std::string &json, const std::string &schema_text,
                                      std::string_view node_id,
                                      util::DiagnosticEmitter emit_error) {
  return with_config_json(
      json, schema_text, emit_error,
      [&](const fb::SimulationConfig *config) -> util::FailureOr<NodeDeviceIdentityConfig> {
        auto graph = system_graph_from_fb(config, emit_error);
        if (graph.failed()) {
          return util::Result::failure();
        }
        auto selection = selected_node(config, graph.value(), node_id, emit_error);
        if (selection.failed()) {
          return util::Result::failure();
        }
        const SystemNode &node = *selection.value();
        auto topology = execution_topology(
            config->topology() ? config->topology()->root() : nullptr, emit_error);
        if (topology.failed()) {
          return util::Result::failure();
        }

        NodeDeviceIdentityConfig identity;
        identity.local_node_id = node.id;
        identity.num_xcc = topology.value().xcds;
        identity.publish_peer_links = !graph.value().explicit_manifest;
        if (config->vm() && config->vm()->gpu()) {
          identity.pci = pci_device_from_fb(config->vm()->gpu()->pci());
        }
        identity.devices.reserve(node.gpus.size());
        for (const auto &gpu : node.gpus) {
          auto device = gpu.device;
          if (device.present) {
            (void)resolve_gpu_generation_topology(device);
          }
          identity.devices.push_back(std::move(device));
        }
        return identity;
      });
}

util::FailureOr<ExecutionThreadSettings>
load_execution_thread_settings(const std::string &json_path, const std::string &schema_text,
                               util::DiagnosticEmitter emit_error) {
  auto json = read_config_file(json_path, emit_error);
  if (json.failed()) {
    return util::Result::failure();
  }
  return load_execution_thread_settings_from_string(json.value(), schema_text, emit_error);
}

util::FailureOr<ExecutionThreadSettings>
load_execution_thread_settings_from_string(const std::string &json, const std::string &schema_text,
                                           util::DiagnosticEmitter emit_error) {
  return load_execution_thread_settings_from_string_for_node(json, schema_text, {}, emit_error);
}

util::FailureOr<ExecutionThreadSettings>
load_execution_thread_settings_for_node(const std::string &json_path,
                                        const std::string &schema_text, std::string_view node_id,
                                        util::DiagnosticEmitter emit_error) {
  auto json = read_config_file(json_path, emit_error);
  if (json.failed()) {
    return util::Result::failure();
  }
  return load_execution_thread_settings_from_string_for_node(json.value(), schema_text, node_id,
                                                             emit_error);
}

util::FailureOr<ExecutionThreadSettings> load_execution_thread_settings_from_string_for_node(
    const std::string &json, const std::string &schema_text, std::string_view node_id,
    util::DiagnosticEmitter emit_error) {
  return with_config_json(
      json, schema_text, emit_error,
      [node_id,
       emit_error](const fb::SimulationConfig *config) -> util::FailureOr<ExecutionThreadSettings> {
        auto graph = system_graph_from_fb(config, emit_error);
        if (graph.failed()) {
          return util::Result::failure();
        }
        auto selection = selected_node(config, graph.value(), node_id, emit_error);
        if (selection.failed()) {
          return util::Result::failure();
        }
        const SystemNode &node = *selection.value();
        return execution_thread_settings(config, static_cast<uint32_t>(node.gpus.size()),
                                         emit_error);
      });
}

util::Result validate_config(const std::string &json_path, const std::string &schema_text,
                             util::DiagnosticEmitter emit_error) {
  auto json = read_config_file(json_path, emit_error);
  if (json.failed()) {
    return util::Result::failure();
  }
  return with_config_json(json.value(), schema_text, emit_error,
                          [emit_error](const fb::SimulationConfig *config) -> util::Result {
                            auto result = build_from_fb(config, amdgpu::available_host_threads(),
                                                        {}, emit_error, BuildMode::Validate);
                            return result.failed() ? util::Result::failure()
                                                   : util::Result::success();
                          });
}

util::FailureOr<LoadedConfig> load_config_for_node(const std::string &json_path,
                                                   const std::string &schema_text,
                                                   std::string_view node_id,
                                                   util::DiagnosticEmitter emit_error,
                                                   uint32_t host_threads) {
  auto json = read_config_file(json_path, emit_error);
  if (json.failed()) {
    return util::Result::failure();
  }
  return load_config_from_string_for_node(json.value(), schema_text, node_id, emit_error,
                                          host_threads);
}

util::FailureOr<LoadedConfig> load_config_for_node(const std::string &json_path,
                                                   const std::string &schema_text,
                                                   std::string_view node_id,
                                                   util::DiagnosticEmitter emit_error) {
  return load_config_for_node(json_path, schema_text, node_id, emit_error,
                              amdgpu::available_host_threads());
}

util::FailureOr<LoadedConfig> load_config(const std::string &json_path,
                                          const std::string &schema_text,
                                          util::DiagnosticEmitter emit_error,
                                          uint32_t host_threads) {
  return load_config_for_node(json_path, schema_text, {}, emit_error, host_threads);
}

util::FailureOr<LoadedConfig> load_config(const std::string &json_path,
                                          const std::string &schema_text,
                                          util::DiagnosticEmitter emit_error) {
  return load_config(json_path, schema_text, emit_error, amdgpu::available_host_threads());
}

util::FailureOr<LoadedConfig> load_config_from_string(const std::string &json,
                                                      const std::string &schema_text,
                                                      util::DiagnosticEmitter emit_error,
                                                      uint32_t host_threads) {
  return load_config_from_string_for_node(json, schema_text, {}, emit_error, host_threads);
}

util::FailureOr<LoadedConfig> load_config_from_string(const std::string &json,
                                                      const std::string &schema_text,
                                                      util::DiagnosticEmitter emit_error) {
  return load_config_from_string(json, schema_text, emit_error, amdgpu::available_host_threads());
}

util::FailureOr<LoadedConfig> load_config_from_string_for_node(const std::string &json,
                                                               const std::string &schema_text,
                                                               std::string_view node_id,
                                                               util::DiagnosticEmitter emit_error,
                                                               uint32_t host_threads) {
  return with_config_json(json, schema_text, emit_error,
                          [host_threads, node_id, emit_error](const fb::SimulationConfig *fb) {
                            return build_from_fb(fb, host_threads, node_id, emit_error);
                          });
}

util::FailureOr<LoadedConfig> load_config_from_string_for_node(const std::string &json,
                                                               const std::string &schema_text,
                                                               std::string_view node_id,
                                                               util::DiagnosticEmitter emit_error) {
  return load_config_from_string_for_node(json, schema_text, node_id, emit_error,
                                          amdgpu::available_host_threads());
}

util::FailureOr<LoadedConfig> load_config_from_string(
    const std::string &json, const std::string &schema_text, util::DiagnosticEmitter emit_error,
    uint32_t host_threads,
    std::shared_ptr<amdgpu::matrix_coexecution::ExecutionResources> async_resources) {
  return with_config_json(json, schema_text, emit_error,
                          [host_threads, emit_error, async_resources = std::move(async_resources)](
                              const fb::SimulationConfig *fb_config) mutable {
                            return build_from_fb(fb_config, host_threads, {}, emit_error,
                                                 BuildMode::Full,
                                                 std::optional{std::move(async_resources)});
                          });
}

const amdgpu::ComputeUnitCore::Config *
topology_compute_unit_settings(const simdojo::Component &component) {
  return topology_compute_unit_config(&component);
}

void for_each_shader_engine_compute_unit(simdojo::CompositeComponent &shader_engine,
                                         const std::function<void(simdojo::Component &)> &visit) {
  for (const auto &child : shader_engine.children()) {
    if (topology_compute_unit_config(child.get())) {
      visit(*child);
    } else if (auto *wgp = dynamic_cast<amdgpu::WorkgroupProcessor *>(child.get())) {
      for (const auto &cu : wgp->children()) {
        if (topology_compute_unit_config(cu.get())) {
          visit(*cu);
        }
      }
    }
  }
}

} // namespace config
} // namespace rocjitsu
