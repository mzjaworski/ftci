//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

#include "../../../include/ftci/instruction/derived/blinearaccout.hpp"
#include "../../../include/ftci/utils/range.hpp"

mz::ftci::instruction::BLINEARACCOUT::BLINEARACCOUT(const std::size_t max_in_reg, const std::size_t max_gpr_reg, const std::size_t max_out_reg, const std::string& activation_function):
    instruction(3 + max_out_reg + max_gpr_reg + max_in_reg), activation_function(mz::ftci::utils::activation_function::lookup(activation_function)), max_in_reg(max_in_reg), max_gpr_reg(max_gpr_reg), max_out_reg(max_out_reg) {}

void mz::ftci::instruction::BLINEARACCOUT::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {

    // compute parameters
    const std::size_t in_reg = static_cast<std::size_t>(std::abs(opcodes[0])) % (max_in_reg + 1);
    const std::size_t gpr_reg = static_cast<std::size_t>(std::abs(opcodes[1])) % (max_gpr_reg + 1);
    const std::size_t out_reg = static_cast<std::size_t>(std::abs(opcodes[2])) % (max_out_reg + 1);
    const std::size_t bias_start_offset = (in_reg + gpr_reg) * (out_reg + gpr_reg);

    // early return if there are no input/output nodes
    if ((in_reg + gpr_reg == 0) || (out_reg + gpr_reg == 0))  return;

    const torch::Tensor memory = ps->_dst[ps->stats.get(mz::ftci::interpreter::statistics::type::instructions_executed)];
    const torch::Tensor weight = memory.narrow(0, 0, static_cast<long>(bias_start_offset)).view({static_cast<long>(out_reg + gpr_reg), static_cast<long>(in_reg + gpr_reg)});
    const torch::Tensor bias = memory.narrow(0, static_cast<long>(bias_start_offset), static_cast<long>(out_reg + gpr_reg));

    std::vector<torch::Tensor> data_tensors;
    data_tensors.reserve(in_reg + gpr_reg);

    for (std::size_t i = 0; i < in_reg; ++i) {
        const auto source = opcodes[3 + max_out_reg + max_gpr_reg + i];
        data_tensors.push_back(ps->_ir[source]);
    }

    for (std::size_t i = 0; i < gpr_reg; ++i) {
        const auto source = opcodes[3 + max_out_reg + i];
        data_tensors.push_back(ps->_gpr[source]);
    }

    torch::Tensor data = torch::stack(data_tensors).transpose(0, 1);
    data = activation_function(torch::nn::functional::linear(data, weight, bias)).transpose(0, 1);

    for (std::size_t i = 0; i < out_reg; ++i) {
        const auto destination = opcodes[3 + i];
        const long source = i;
        ps->_or[destination] = ps->_or[destination] + data[source];
    }

    for (std::size_t i = 0; i < gpr_reg; ++i) {
        const auto destination = opcodes[3 + max_out_reg + i];
        const long source = out_reg + i;
        ps->_gpr[destination].set_data(data[source]);
    }
}

void mz::ftci::instruction::BLINEARACCOUT::update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    // compute parameters
    const std::size_t in_reg = static_cast<std::size_t>(std::abs(opcodes[0])) % (max_in_reg + 1);
    const std::size_t gpr_reg = static_cast<std::size_t>(std::abs(opcodes[1])) % (max_gpr_reg + 1);
    const std::size_t out_reg = static_cast<std::size_t>(std::abs(opcodes[2])) % (max_out_reg + 1);

    // early return if there are no input/output nodes
    if ((in_reg + gpr_reg == 0) || (out_reg + gpr_reg == 0))  return;

    std::vector<std::tuple<std::vector<int64_t>, std::vector<int64_t>>> ranges;
    ranges.reserve(in_reg + gpr_reg);

    for (std::size_t i = 0; i < in_reg; ++i) {
        const auto source = opcodes[3 + max_out_reg + max_gpr_reg + i];
        ranges.push_back(ps->_ir[source].get_range());
    }

    for (std::size_t i = 0; i < gpr_reg; ++i) {
        const auto source = opcodes[3 + max_out_reg + i];
        ranges.push_back(ps->_gpr[source].get_range());
    }

    const storage::index_range intersection = mz::ftci::utils::range::intersection(ranges);

    for (std::size_t i = 0; i < out_reg; ++i) {
        const auto destination = opcodes[3 + i];
        ps->_or[destination].set_range(intersection);
    }

    for (std::size_t i = 0; i < gpr_reg; ++i) {
        const auto destination = opcodes[3 + max_out_reg + i];
        ps->_gpr[destination].set_range(intersection);
    }
}

void mz::ftci::instruction::BLINEARACCOUT::update_statistics(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const std::size_t in_reg = static_cast<std::size_t>(std::abs(opcodes[0])) % (max_in_reg + 1);
    const std::size_t gpr_reg = static_cast<std::size_t>(std::abs(opcodes[1])) % (max_gpr_reg + 1);
    const std::size_t out_reg = static_cast<std::size_t>(std::abs(opcodes[2])) % (max_out_reg + 1);

    const std::size_t total_memory = ((in_reg + gpr_reg) * (out_reg + gpr_reg)) + (out_reg + gpr_reg);

    // early return if there are no input/output nodes
    if ((in_reg + gpr_reg == 0) || (out_reg + gpr_reg == 0))  return;

    ps->stats.increment(mz::ftci::interpreter::statistics::type::input_register_access, static_cast<double>(in_reg));
    ps->stats.increment(mz::ftci::interpreter::statistics::type::output_register_access, static_cast<double>(out_reg));
    ps->stats.increment(mz::ftci::interpreter::statistics::type::external_memory_access, static_cast<double>(total_memory));
}

std::size_t mz::ftci::instruction::BLINEARACCOUT::memory_budget() const {
    return ((max_in_reg + max_gpr_reg) * (max_out_reg + max_gpr_reg)) + (max_out_reg + max_gpr_reg);
}
