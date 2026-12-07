//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

#include "../../../include/ftci/instruction/derived/casualconv1daccout.hpp"
#include "../../../include/ftci/utils/range.hpp"

mz::ftci::instruction::CASUALCONV1DACCOUT::CASUALCONV1DACCOUT(const std::size_t max_in_reg_1, const std::size_t max_in_reg_2, const std::size_t max_out_reg_1, const std::size_t max_out_reg_2, const std::size_t max_kernel, const std::size_t max_dilation, const std::string& activation_function):
    instruction(7 + max_out_reg_2 + max_out_reg_1 + max_in_reg_2 + max_in_reg_1), activation_function(mz::ftci::utils::activation_function::lookup(activation_function)), max_in_reg_1(max_in_reg_1), max_in_reg_2(max_in_reg_2), max_out_reg_1(max_out_reg_1), max_out_reg_2(max_out_reg_2), max_kernel(max_kernel), max_dilation(max_dilation), stride(1) {}

void mz::ftci::instruction::CASUALCONV1DACCOUT::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {

    // compute parameters
    const std::size_t in_reg_1 = static_cast<std::size_t>(std::abs(opcodes[0])) % (max_in_reg_1 + 1);
    const std::size_t in_reg_2 = static_cast<std::size_t>(std::abs(opcodes[1])) % (max_in_reg_2 + 1);
    const std::size_t out_reg_1 = static_cast<std::size_t>(std::abs(opcodes[2])) % (max_out_reg_1 + 1);
    const std::size_t out_reg_2 = static_cast<std::size_t>(std::abs(opcodes[3])) % (max_out_reg_2 + 1);

    const std::size_t kernel_size = std::max(static_cast<std::size_t>(std::abs(opcodes[4])) % (max_kernel + 1), static_cast<std::size_t>(3));
    const std::size_t dilation = std::max(std::min(static_cast<std::size_t>(std::abs(opcodes[5])) % static_cast<std::size_t>(std::floor((kernel_size - 1) / stride)), max_dilation), static_cast<std::size_t>(1));
    const std::size_t padding = (kernel_size - 1) * dilation;

    // early return if there are no input/output nodes
    if ((in_reg_1 + in_reg_2 == 0) || (out_reg_1 + out_reg_2 == 0))  return;

    // use this information to shape parameter tensor correctly
    const torch::Tensor memory = ps->_dst[opcodes[6]];
    const std::size_t weights_end = (in_reg_1 + in_reg_2) * (out_reg_1 + out_reg_2) * kernel_size;

    // extract weights and parameters of the convolution
    const torch::Tensor weights = memory.slice(0, 0, weights_end).view({static_cast<long>(out_reg_1 + out_reg_2), static_cast<long>(in_reg_1 + in_reg_2), static_cast<long>(kernel_size)});
    const torch::Tensor bias = memory.slice(0, weights_end, weights_end + (out_reg_1 + out_reg_2));

    // assemble data tensor
    std::vector<torch::Tensor> data_tensors;
    data_tensors.reserve(in_reg_1 + in_reg_2);

    for (std::size_t i = 0; i < in_reg_1; ++i) {
        const auto source = opcodes[7 + max_out_reg_2 + max_out_reg_1 + max_in_reg_2 + i];
        data_tensors.push_back(ps->_ir[source]);
    }

    for (std::size_t i = 0; i < in_reg_2; ++i) {
        const auto source = opcodes[7 + max_out_reg_2 + max_out_reg_1 + i];
        data_tensors.push_back(ps->_gpr[source]);
    }

    torch::Tensor data = torch::stack(data_tensors).unsqueeze_(0);

    // compute convolutions
    data = torch::nn::functional::pad(data, torch::nn::functional::PadFuncOptions({static_cast<long>(padding), 0}));
    data = torch::nn::functional::conv1d(data, weights, torch::nn::functional::Conv1dFuncOptions().bias(bias).dilation(static_cast<long>(dilation)).stride(static_cast<long>(stride)));
    data = activation_function(data).squeeze_(0);

    // write data back into correct registers
    for (std::size_t i = 0; i < out_reg_1; ++i) {
        const auto destination = opcodes[7 + max_out_reg_2 + i];
        const long source = i;
        ps->_or[destination] = ps->_or[destination] + data[source];
    }

    for (std::size_t i = 0; i < out_reg_2; ++i) {
        const auto destination = opcodes[7 + i];
        const long source = out_reg_1 + i;
        ps->_gpr[destination].set_data(data[source]);
    }
}

void mz::ftci::instruction::CASUALCONV1DACCOUT::update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {

    // compute parameters
    const std::size_t in_reg_1 = static_cast<std::size_t>(std::abs(opcodes[0])) % (max_in_reg_1 + 1);
    const std::size_t in_reg_2 = static_cast<std::size_t>(std::abs(opcodes[1])) % (max_in_reg_2 + 1);
    const std::size_t out_reg_1 = static_cast<std::size_t>(std::abs(opcodes[2])) % (max_out_reg_1 + 1);
    const std::size_t out_reg_2 = static_cast<std::size_t>(std::abs(opcodes[3])) % (max_out_reg_2 + 1);
    const std::size_t kernel_size = std::max(static_cast<std::size_t>(std::abs(opcodes[4])) % (max_kernel + 1), static_cast<std::size_t>(3));
    const std::size_t dilation = std::max(std::min(static_cast<std::size_t>(std::abs(opcodes[5])) % static_cast<std::size_t>(std::floor((kernel_size - 1) / stride)), max_dilation), static_cast<std::size_t>(1));
    const std::size_t padding = (kernel_size - 1) * dilation;

    // early return if there are no input/output nodes
    if ((in_reg_1 + in_reg_2 == 0) || (out_reg_1 + out_reg_2 == 0))  return;

    std::vector<std::tuple<std::vector<int64_t>, std::vector<int64_t>>> ranges;
    ranges.reserve(in_reg_1 + in_reg_2);

    for (std::size_t i = 0; i < in_reg_1; ++i) {
        const auto source = opcodes[7 + max_out_reg_2 + max_out_reg_1 + max_in_reg_2 + i];
        ranges.push_back(ps->_ir[source].get_range());
    }

    for (std::size_t i = 0; i < in_reg_2; ++i) {
        const auto source = opcodes[7 + max_out_reg_2 + max_out_reg_1 + i];
        ranges.push_back(ps->_gpr[source].get_range());
    }

    const storage::index_range intersection = mz::ftci::utils::range::intersection(ranges);

    std::vector<int64_t> lower_bound = std::vector<int64_t>(intersection.lb().size(), 0.0);
    std::vector<int64_t> upper_bound = std::vector<int64_t>(intersection.ub().size(), 0.0);
    lower_bound.back() += static_cast<int64_t>(padding);

    for (std::size_t i = 0; i < out_reg_1; ++i) {
        const auto destination = opcodes[7 + max_out_reg_2 + i];
        ps->_or[destination].set_range(intersection);
    }

    for (std::size_t i = 0; i < out_reg_2; ++i) {
        const auto destination = opcodes[7 + i];
        ps->_gpr[destination].set_range(intersection);
    }
}

void mz::ftci::instruction::CASUALCONV1DACCOUT::update_statistics(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const std::size_t in_reg_1 = static_cast<std::size_t>(std::abs(opcodes[0])) % (max_in_reg_1 + 1);
    const std::size_t in_reg_2 = static_cast<std::size_t>(std::abs(opcodes[1])) % (max_in_reg_2 + 1);
    const std::size_t out_reg_1 = static_cast<std::size_t>(std::abs(opcodes[2])) % (max_out_reg_1 + 1);
    const std::size_t out_reg_2 = static_cast<std::size_t>(std::abs(opcodes[3])) % (max_out_reg_2 + 1);
    const std::size_t kernel_size = std::max(static_cast<std::size_t>(std::abs(opcodes[4])) % (max_kernel + 1), static_cast<std::size_t>(3));

    const std::size_t total_memory = ((in_reg_1 + in_reg_2) * (out_reg_1 + out_reg_2) * kernel_size) + (out_reg_1 + out_reg_2);

    // early return if there are no input/output nodes
    if ((in_reg_1 + in_reg_2 == 0) || (out_reg_1 + out_reg_2 == 0))  return;

    ps->stats.increment(mz::ftci::interpreter::statistics::type::input_register_access, static_cast<double>(in_reg_1));
    ps->stats.increment(mz::ftci::interpreter::statistics::type::output_register_access, static_cast<double>(out_reg_1));
    ps->stats.increment(mz::ftci::interpreter::statistics::type::external_memory_access, static_cast<double>(total_memory));
}

std::size_t mz::ftci::instruction::CASUALCONV1DACCOUT::memory_budget() const {
    return ((max_in_reg_1 + max_in_reg_2) * (max_out_reg_1 + max_out_reg_2) * max_kernel) + (max_out_reg_1 + max_out_reg_2);
}