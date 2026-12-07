//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

#include "../../../include/ftci/instruction/derived/slinearaccout.hpp"
#include "../../../include/ftci/utils/range.hpp"

mz::ftci::instruction::SLINEARACCOUT::SLINEARACCOUT(const std::size_t max_in_reg_1, const std::size_t max_in_reg_2, const std::size_t max_out_reg_1, const std::size_t max_out_reg_2, const std::string& activation_function):
    instruction(9), activation_function(mz::ftci::utils::activation_function::lookup(activation_function)), max_in_reg_1(max_in_reg_1), max_in_reg_2(max_in_reg_2), max_out_reg_1(max_out_reg_1), max_out_reg_2(max_out_reg_2) {}

void mz::ftci::instruction::SLINEARACCOUT::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {

    // compute parameters
    const std::size_t in_reg_1 = static_cast<std::size_t>(std::abs(opcodes[0])) % (max_in_reg_1 + 1);
    const std::size_t in_reg_1_start = static_cast<std::size_t>(std::abs(opcodes[1]));
    const std::size_t in_reg_1_end = in_reg_1_start + in_reg_1;

    const std::size_t in_reg_2 = static_cast<std::size_t>(std::abs(opcodes[2])) % (max_in_reg_2 + 1);
    const std::size_t in_reg_2_start = static_cast<std::size_t>(std::abs(opcodes[3]));
    const std::size_t in_reg_2_end = in_reg_2_start + in_reg_2;

    const std::size_t out_reg_1 = static_cast<std::size_t>(std::abs(opcodes[4])) % (max_out_reg_1 + 1);
    const std::size_t out_reg_1_start = static_cast<std::size_t>(std::abs(opcodes[5]));

    const std::size_t out_reg_2 = static_cast<std::size_t>(std::abs(opcodes[6])) % (max_out_reg_2 + 1);
    const std::size_t out_reg_2_start = static_cast<std::size_t>(std::abs(opcodes[7]));

    const std::size_t bias_start_offset = (in_reg_1 + in_reg_2) * (out_reg_1 + out_reg_2);

    // early return if there are no input/output nodes
    if ((in_reg_1 + in_reg_2 == 0) || (out_reg_1 + out_reg_2 == 0))  return;

    const torch::Tensor memory = ps->_dst[opcodes[8]];
    const torch::Tensor weight = memory.narrow(0, 0, static_cast<long>(bias_start_offset)).view({static_cast<long>(out_reg_1 + out_reg_2), static_cast<long>(in_reg_1 + in_reg_2)});
    const torch::Tensor bias = memory.narrow(0, static_cast<long>(bias_start_offset), static_cast<long>(out_reg_1 + out_reg_2));

    std::vector<torch::Tensor> data_tensors;
    data_tensors.reserve(in_reg_1 + in_reg_2);

    for (std::size_t i = in_reg_1_start; i < in_reg_1_end; ++i) {
        data_tensors.push_back(ps->_ir[i]);
    }

    for (std::size_t i = in_reg_2_start; i < in_reg_2_end; ++i) {
        data_tensors.push_back(ps->_gpr[i]);
    }

    torch::Tensor data = torch::stack(data_tensors).transpose(0, 1);
    data = activation_function(torch::nn::functional::linear(data, weight, bias)).transpose(0, 1);

    for (std::size_t i = 0; i < out_reg_1; ++i) {
        ps->_or[out_reg_1_start + i] = ps->_or[out_reg_1_start + i] + data[static_cast<long>(i)];
    }

    for (std::size_t i = 0; i < out_reg_2; ++i) {
        ps->_gpr[out_reg_2_start + i].set_data(data[static_cast<long>(out_reg_1 + i)]);
    }
}

void mz::ftci::instruction::SLINEARACCOUT::update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {

    // compute parameters
    const std::size_t in_reg_1 = static_cast<std::size_t>(std::abs(opcodes[0])) % (max_in_reg_1 + 1);
    const std::size_t in_reg_1_start = static_cast<std::size_t>(std::abs(opcodes[1]));
    const std::size_t in_reg_1_end = in_reg_1_start + in_reg_1;

    const std::size_t in_reg_2 = static_cast<std::size_t>(std::abs(opcodes[2])) % (max_in_reg_2 + 1);
    const std::size_t in_reg_2_start = static_cast<std::size_t>(std::abs(opcodes[3]));
    const std::size_t in_reg_2_end = in_reg_2_start + in_reg_2;

    const std::size_t out_reg_1 = static_cast<std::size_t>(std::abs(opcodes[4])) % (max_out_reg_1 + 1);
    const std::size_t out_reg_1_start = static_cast<std::size_t>(std::abs(opcodes[5]));

    const std::size_t out_reg_2 = static_cast<std::size_t>(std::abs(opcodes[6])) % (max_out_reg_2 + 1);
    const std::size_t out_reg_2_start = static_cast<std::size_t>(std::abs(opcodes[7]));

    // early return if there are no input/output nodes
    if ((in_reg_1 + in_reg_2 == 0) || (out_reg_1 + out_reg_2 == 0))  return;

    std::vector<std::tuple<std::vector<int64_t>, std::vector<int64_t>>> ranges;
    ranges.reserve(in_reg_1 + in_reg_2);

    for (std::size_t i = in_reg_1_start; i < in_reg_1_end; ++i) {
        ranges.push_back(ps->_ir[i].get_range());
    }

    for (std::size_t i = in_reg_2_start; i < in_reg_2_end; ++i) {
        ranges.push_back(ps->_gpr[i].get_range());
    }

    const storage::index_range intersection = mz::ftci::utils::range::intersection(ranges);

    for (std::size_t i = 0; i < out_reg_1; ++i) {
        ps->_or[out_reg_1_start + i].set_range(intersection);
    }

    for (std::size_t i = 0; i < out_reg_2; ++i) {
        ps->_gpr[out_reg_2_start + i].set_range(intersection);
    }
}

void mz::ftci::instruction::SLINEARACCOUT::update_statistics(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const std::size_t in_reg_1 = static_cast<std::size_t>(std::abs(opcodes[0])) % (max_in_reg_1 + 1);
    const std::size_t in_reg_2 = static_cast<std::size_t>(std::abs(opcodes[2])) % (max_in_reg_2 + 1);
    const std::size_t out_reg_1 = static_cast<std::size_t>(std::abs(opcodes[4])) % (max_out_reg_1 + 1);
    const std::size_t out_reg_2 = static_cast<std::size_t>(std::abs(opcodes[6])) % (max_out_reg_2 + 1);

    const std::size_t total_memory = ((in_reg_1 + in_reg_2) * (out_reg_1 + out_reg_2)) + (out_reg_1 + out_reg_2);

    // early return if there are no input/output nodes
    if ((in_reg_1 + in_reg_2 == 0) || (out_reg_1 + out_reg_2 == 0))  return;

    ps->stats.increment(mz::ftci::interpreter::statistics::type::input_register_access, static_cast<double>(in_reg_1));
    ps->stats.increment(mz::ftci::interpreter::statistics::type::output_register_access, static_cast<double>(out_reg_1));
    ps->stats.increment(mz::ftci::interpreter::statistics::type::external_memory_access, static_cast<double>(total_memory));
}

std::size_t mz::ftci::instruction::SLINEARACCOUT::memory_budget() const {
    return ((max_in_reg_1 + max_in_reg_2) * (max_out_reg_1 + max_out_reg_2)) + (max_out_reg_1 + max_out_reg_2);
}