//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

#include "../../../include/ftci/instruction/derived/split_window_linear.hpp"
#include "../../../include/ftci/utils/range.hpp"

mz::ftci::instruction::split_window_linear::split_window_linear(const std::size_t max_in_reg_1, const std::size_t max_in_reg_2, const std::size_t max_out_reg_1, const std::size_t max_out_reg_2, const std::size_t max_window, const double dropout, const std::string& gpr_activation_function, const std::string& or_activation_function):
    instruction(5 + max_out_reg_2 + max_out_reg_1 + max_in_reg_2 + max_in_reg_1), gpr_activation_function(mz::ftci::utils::activation_function::lookup(gpr_activation_function)), or_activation_function(mz::ftci::utils::activation_function::lookup(or_activation_function)),
    dropout(dropout), max_window(max_window), max_in_reg_1(max_in_reg_1), max_in_reg_2(max_in_reg_2), max_out_reg_1(max_out_reg_1), max_out_reg_2(max_out_reg_2) {}

void mz::ftci::instruction::split_window_linear::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {

    // compute parameters
    const std::size_t in_reg_1 = static_cast<std::size_t>(std::abs(opcodes[0])) % (max_in_reg_1 + 1);
    const std::size_t in_reg_2 = static_cast<std::size_t>(std::abs(opcodes[1])) % (max_in_reg_2 + 1);
    const std::size_t out_reg_1 = static_cast<std::size_t>(std::abs(opcodes[2])) % (max_out_reg_1 + 1);
    const std::size_t out_reg_2 = static_cast<std::size_t>(std::abs(opcodes[3])) % (max_out_reg_2 + 1);
    const std::size_t window_length = std::max(static_cast<std::size_t>(std::abs(opcodes[4])) % (max_window + 1), static_cast<std::size_t>(1));
    const std::size_t bias_start_offset = (max_in_reg_1 + max_in_reg_2) * (max_out_reg_1 + max_out_reg_2) * max_window;

    // early return if there are no input/output nodes
    if ((in_reg_1 + in_reg_2 == 0) || (out_reg_1 + out_reg_2 == 0))  return;

    const torch::Tensor memory = ps->_dst[ps->stats.get(mz::ftci::interpreter::statistics::type::instructions_executed)];

    // fetch memory from global offsets
    torch::Tensor weight = memory.narrow(0, 0, static_cast<long>(bias_start_offset)).view({static_cast<long>(max_out_reg_1 + max_out_reg_2), static_cast<long>((max_in_reg_1 + max_in_reg_2) * max_window)});
    torch::Tensor bias = memory.narrow(0, static_cast<long>(bias_start_offset), static_cast<long>(max_out_reg_1 + max_out_reg_2));

    // fetch activated entries
    {
        std::vector<int64_t> out_indices;
        out_indices.reserve(static_cast<size_t>(out_reg_1 + out_reg_2));
        for (int64_t i = 0; i < static_cast<int64_t>(out_reg_1); ++i) out_indices.push_back(i);
        for (int64_t i = 0; i < static_cast<int64_t>(out_reg_2); ++i) out_indices.push_back(i + static_cast<int64_t>(max_out_reg_1));

        std::vector<int64_t> in_indices;
        in_indices.reserve(static_cast<size_t>((in_reg_1 + in_reg_2) * window_length));

        // in_reg_1
        for (int64_t i = 0; i < static_cast<int64_t>(in_reg_1); ++i)
            for (int64_t w = 0; w < static_cast<int64_t>(window_length); ++w)
                in_indices.push_back(i * static_cast<int64_t>(max_window) + w);

        // in_reg_2
        for (int64_t i = 0; i < static_cast<int64_t>(in_reg_2); ++i)
            for (int64_t w = 0; w < static_cast<int64_t>(window_length); ++w)
                in_indices.push_back((i + static_cast<int64_t>(max_in_reg_1)) * static_cast<int64_t>(max_window) + w);

        const auto out_idx = torch::tensor(out_indices, torch::TensorOptions().dtype(torch::kLong)).to(memory.device());
        const auto in_idx = torch::tensor(in_indices,  torch::TensorOptions().dtype(torch::kLong)).to(memory.device());

        weight = weight.index_select(0, out_idx)
                       .index_select(1, in_idx)
                       .contiguous();

        bias = bias.index_select(0, out_idx)
                   .contiguous();
    }

    std::vector<torch::Tensor> data_tensors;
    data_tensors.reserve(in_reg_1 + in_reg_2);

    // load data
    for (std::size_t i = 0; i < in_reg_1; ++i) {
        const auto source = opcodes[5 + max_out_reg_2 + max_out_reg_1 + max_in_reg_2 + i];
        data_tensors.push_back(ps->_ir[source]);
    }

    for (std::size_t i = 0; i < in_reg_2; ++i) {
        const auto source = opcodes[5 + max_out_reg_2 + max_out_reg_1 + i];
        data_tensors.push_back(ps->_gpr[source]);
    }

    torch::Tensor data = torch::stack(data_tensors);

    // conditionally apply dropout
    if (dropout > 0.0) {
        data = torch::dropout(data, dropout, true);
    }

    // perform transformation
    data = torch::nn::functional::pad(data, torch::nn::functional::PadFuncOptions({static_cast<long>(window_length - 1), 0}));
    data = data.transpose(0, 1);
    data = data.unfold(0, static_cast<int64_t>(window_length), 1);
    data = data.reshape({-1, static_cast<long>(window_length * (in_reg_1 + in_reg_2))});
    data = torch::nn::functional::linear(data, weight, bias).transpose(0, 1);

    auto or_data = or_activation_function(data.index({torch::indexing::Slice(0, out_reg_1), torch::indexing::Slice()}));
    auto gpr_data = gpr_activation_function(data.index({torch::indexing::Slice(out_reg_1, out_reg_1 + out_reg_2), torch::indexing::Slice()}));

    // write back
    for (std::size_t i = 0; i < out_reg_1; ++i) {
        const auto destination = opcodes[5 + max_out_reg_2 + i];
        const long source = i;
        ps->_or[destination] = ps->_or[destination] + or_data[source];
    }

    for (std::size_t i = 0; i < out_reg_2; ++i) {
        const auto destination = opcodes[5 + i];
        const long source = i;
        ps->_gpr[destination].set_data(gpr_data[source]);
    }
}

void mz::ftci::instruction::split_window_linear::update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    // compute parameters
    const std::size_t in_reg_1 = static_cast<std::size_t>(std::abs(opcodes[0])) % (max_in_reg_1 + 1);
    const std::size_t in_reg_2 = static_cast<std::size_t>(std::abs(opcodes[1])) % (max_in_reg_2 + 1);
    const std::size_t out_reg_1 = static_cast<std::size_t>(std::abs(opcodes[2])) % (max_out_reg_1 + 1);
    const std::size_t out_reg_2 = static_cast<std::size_t>(std::abs(opcodes[3])) % (max_out_reg_2 + 1);
    const std::size_t window_length = std::max(static_cast<std::size_t>(std::abs(opcodes[4])) % (max_window + 1), static_cast<std::size_t>(1));

    // early return if there are no input/output nodes
    if ((in_reg_1 + in_reg_2 == 0) || (out_reg_1 + out_reg_2 == 0))  return;

    std::vector<std::tuple<std::vector<int64_t>, std::vector<int64_t>>> ranges;
    ranges.reserve(in_reg_1 + in_reg_2);

    for (std::size_t i = 0; i < in_reg_1; ++i) {
        const auto source = opcodes[5 + max_out_reg_2 + max_out_reg_1 + max_in_reg_2 + i];
        ranges.push_back(ps->_ir[source].get_range());
    }

    for (std::size_t i = 0; i < in_reg_2; ++i) {
        const auto source = opcodes[5 + max_out_reg_2 + max_out_reg_1 + i];
        ranges.push_back(ps->_gpr[source].get_range());
    }

    // compute range intersection
    storage::index_range intersection = mz::ftci::utils::range::intersection(ranges);

    std::vector<int64_t> lower_bound = std::vector<int64_t>(intersection.lb().size(), 0.0);
    std::vector<int64_t> upper_bound = std::vector<int64_t>(intersection.ub().size(), 0.0);
    lower_bound.back() += static_cast<int64_t>(window_length - 1);

    intersection = intersection + storage::index_range(lower_bound, upper_bound);

    for (std::size_t i = 0; i < out_reg_1; ++i) {
        const auto destination = opcodes[5 + max_out_reg_2 + i];
        ps->_or[destination].set_range(intersection);
    }

    for (std::size_t i = 0; i < out_reg_2; ++i) {
        const auto destination = opcodes[5 + i];
        ps->_gpr[destination].set_range(intersection);
    }
}

void mz::ftci::instruction::split_window_linear::update_statistics(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const std::size_t in_reg_1 = static_cast<std::size_t>(std::abs(opcodes[0])) % (max_in_reg_1 + 1);
    const std::size_t in_reg_2 = static_cast<std::size_t>(std::abs(opcodes[1])) % (max_in_reg_2 + 1);
    const std::size_t out_reg_1 = static_cast<std::size_t>(std::abs(opcodes[2])) % (max_out_reg_1 + 1);
    const std::size_t out_reg_2 = static_cast<std::size_t>(std::abs(opcodes[3])) % (max_out_reg_2 + 1);
    const std::size_t window_length = std::max(static_cast<std::size_t>(std::abs(opcodes[4])) % (max_window + 1), static_cast<std::size_t>(1));

    const std::size_t total_memory = ((in_reg_1 + in_reg_2) * (out_reg_1 + out_reg_2) * window_length) + (out_reg_1 + out_reg_2);

    // early return if there are no input/output nodes
    if ((in_reg_1 + in_reg_2 == 0) || (out_reg_1 + out_reg_2 == 0))  return;

    ps->stats.increment(mz::ftci::interpreter::statistics::type::input_register_access, static_cast<double>(in_reg_1));
    ps->stats.increment(mz::ftci::interpreter::statistics::type::output_register_access, static_cast<double>(out_reg_1));
    ps->stats.increment(mz::ftci::interpreter::statistics::type::external_memory_access, static_cast<double>(total_memory));
}

std::size_t mz::ftci::instruction::split_window_linear::memory_budget() const {
    return ((max_in_reg_1 + max_in_reg_2) * (max_out_reg_1 + max_out_reg_2) * max_window) + (max_out_reg_1 + max_out_reg_2);
}
