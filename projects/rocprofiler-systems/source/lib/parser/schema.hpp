// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace rocprofsys::parser
{
enum class param_type : std::uint8_t
{
    boolean = 0,
    integer,
    number,
    string,
    path,
    enumeration,
    enumeration_list,
};

enum class param_level : std::uint8_t
{
    basic = 0,
    advanced,
};

using value_map_t = std::map<std::string, std::string, std::less<>>;

/// A deprecated parameter, or deprecated spellings of one.
struct deprecation
{
    /// What to use instead, shown in the warning and in help, such as
    /// "--sampling-freq".
    std::string replacement;
    /// Deprecated spellings among arg and arg_aliases. Empty: the parameter itself, so
    /// every spelling it has is deprecated.
    std::vector<std::string> spellings;
};

struct schema_param
{
    /// Unique key, used by get() and as the key in a configuration file.
    std::string id;
    /// One line of help text.
    std::string description;
    /// More lines of help text, which only the full help prints, after the choices.
    std::vector<std::string> details;
    /// Help heading, and the configuration-file section that holds the parameter.
    std::string category;
    /// basic rows are shown in help by default; advanced rows only when asked for.
    param_level level = param_level::basic;
    /// How a value is parsed and checked.
    param_type type = param_type::string;
    /// Value when no source sets the parameter.
    std::optional<std::string> default_value;
    /// Inclusive bounds of an integer or number.
    std::optional<double> min;
    std::optional<double> max;
    /// Allowed values of an enumeration or enumeration_list.
    std::vector<std::string> choices;
    /// Environment variable that sets the parameter. Without one, the environment does
    /// not set it.
    std::optional<std::string> env;
    /// Command-line spelling, such as "--output-format". Help and errors use it.
    /// Without one, the command line does not set the parameter. A boolean option is a
    /// switch: "--trace" sets true, and "--trace=false" sets false.
    std::optional<std::string> arg;
    /// Other command-line spellings of arg, such as "-f".
    std::vector<std::string> arg_aliases;
    /// Set when the parameter, or some of its spellings, is deprecated. A deprecated
    /// spelling still works and records a warning when the command line uses it.
    std::optional<deprecation> deprecated;
    /// How many tokens follow the option. Unset means one, zero or one for a boolean
    /// (given alone it is true) and for an option with an implicit_value, and any number
    /// for an enumeration_list.
    std::optional<std::size_t> arg_min_count;
    std::optional<std::size_t> arg_max_count;
    /// The value stored when the option is given without one, such as "--cpu" alone,
    /// which makes the value optional: "--cpu 50" is accepted too. Needs arg, and no
    /// arg_min_count above 0. An empty string is the empty list of an enumeration_list.
    /// It ranks below a value given explicitly (config_source::implicit_command_line).
    std::optional<std::string> implicit_value;
    /// Joins the tokens of an option that takes several, such as ":" for "-c a b". Unset
    /// means k_list_separator. Needs an arg_max_count above 1, and is not for an
    /// enumeration_list, whose tokens are always one list.
    std::optional<std::string> separator;
    /// Name of the backend that lists the allowed values at run time, for an
    /// enumeration or enumeration_list. Parsing leaves a name that is not in choices
    /// to that backend, so --amd-smi-metrics temp can name a metric only amd-smi lists.
    std::optional<std::string> backend;
    /// Parameters that cannot be set together with this one.
    std::vector<std::string> conflicts;
    /// Parameters that must also be set when this one is.
    std::vector<std::string> required;
    /// Parameter ids and the values they take when this one is on: set by a source other
    /// than the default, and not false. For example, "--gpu" uses it to set use_amd_smi
    /// and use_process_sampling to "true".
    value_map_t assigns;
    /// Parameter ids that take this parameter's value, as text, when it is on and the
    /// value is not empty: "--cpu 50" forwards 50 to sampling_freq.
    std::vector<std::string> forwards;
    /// For an enumeration_list: boolean parameter ids, each with some of its choices.
    /// When the value names any choice, each target is set to true if the value names
    /// one of its choices and to false otherwise: "--output-format json" sets
    /// json_output to true and trace to false.
    std::map<std::string, std::vector<std::string>, std::less<>> choice_flags;
};

/// Separator between elements of an enumeration_list value.
inline constexpr std::string_view k_list_separator = ",";

/// True when @p spelling, one of the spellings of @p param, is deprecated.
[[nodiscard]] bool
is_deprecated_spelling(const schema_param& param, std::string_view spelling);

/// Split a list on @p separator, trimming each element.
/// One separator at either end is ignored when the value names something, so "a," and
/// ",a" are the list a. Text made only of separators, such as ",", and an empty element
/// inside, as in "a,,b", keep their empty elements for the caller to refuse.
/// @return nullopt when @p separator is empty. An empty @p value is an empty list.
[[nodiscard]] std::optional<std::vector<std::string>>
split_list(std::string_view value, std::string_view separator);

/// Text of a list given as separate items, such as the tokens of one command-line
/// option or the items of a JSON array. A blank item names nothing and is skipped, and
/// a separator already at the boundary between two items is not doubled, so "a," "b"
/// and "a" "," "b" are both "a,b". split_list() reads the result like any other text,
/// so "," alone still names nothing.
[[nodiscard]] std::string
join_list(const std::vector<std::string>& items, std::string_view separator);

/**
 * Parameters for one catalog.
 *
 * Parameters keep insertion order and are indexed by id, environment variable,
 * and every command-line spelling (arg and its aliases).
 */
class schema
{
public:
    void set_version(std::string version);

    /**
     * @return false, leaving the schema unchanged, if the id is empty or already
     *         registered, the environment variable is already registered, a
     *         command-line spelling (arg or an alias) is already registered, repeated,
     *         or empty, aliases are given without arg, or backend is empty or set on a
     *         type other than enumeration or enumeration_list.
     */
    [[nodiscard]] bool add_param(schema_param param);

    [[nodiscard]] const std::string& version() const noexcept { return m_version; }
    [[nodiscard]] const std::vector<schema_param>& params() const noexcept
    {
        return m_params;
    }

    [[nodiscard]] const schema_param* find_param(std::string_view param_id) const;
    [[nodiscard]] const schema_param* find_param_by_env(std::string_view name) const;
    [[nodiscard]] const schema_param* find_param_by_arg(std::string_view name) const;

    [[nodiscard]] std::vector<const schema_param*> params_in_category(
        std::string_view category_id) const;

private:
    using index_map_t = std::map<std::string, std::size_t, std::less<>>;

    [[nodiscard]] const schema_param* find_indexed(const index_map_t& index,
                                                   std::string_view   key) const;

    std::string               m_version;
    std::vector<schema_param> m_params;
    index_map_t               m_param_index;
    index_map_t               m_env_index;
    index_map_t               m_arg_index;
};

}  // namespace rocprofsys::parser
