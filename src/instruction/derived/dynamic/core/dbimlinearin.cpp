#include "../../../../../include/ftci/instruction/derived/dynamic/core/dbimlinearin.hpp"
#include "../../../../../include/ftci/utils/range.hpp"

mz::ftci::instruction::DBIMLINEARIN::DBIMLINEARIN(const std::size_t max_in_reg_1, const std::size_t max_in_reg_2, const std::size_t max_out_reg):
    instruction(max_in_reg_1 + max_in_reg_2 + max_out_reg + 4), max_in_reg_1(max_in_reg_1), max_in_reg_2(max_in_reg_2), max_out_reg(max_out_reg) {}

void mz::ftci::instruction::DBIMLINEARIN::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {

    // compute parameters
    const std::size_t in_reg_1 = std::max(static_cast<std::size_t>(std::abs(opcodes[0])) % (max_in_reg_1 + 1), static_cast<std::size_t>(0));
    const std::size_t in_reg_2 = std::max(static_cast<std::size_t>(std::abs(opcodes[1])) % (max_in_reg_2 + 1), static_cast<std::size_t>(0));
    const std::size_t out_reg = std::max(static_cast<std::size_t>(std::abs(opcodes[2])) % (max_out_reg + 1), static_cast<std::size_t>(1));
    const std::size_t bias_start_offset = (in_reg_1 + in_reg_2) * out_reg;

    // early return if there are no input nodes
    if (in_reg_1 + in_reg_2 == 0) return;

    const torch::Tensor memory = ps->_dst[opcodes[3]];
    const torch::Tensor weight = memory.narrow(0, 0, static_cast<long>(bias_start_offset)).view({static_cast<long>(out_reg), static_cast<long>(in_reg_1 + in_reg_2)});
    const torch::Tensor bias = memory.narrow(0, static_cast<long>(bias_start_offset), static_cast<long>(out_reg));

    std::vector<torch::Tensor> data_tensors;
    data_tensors.reserve(in_reg_1 + in_reg_2);

    for (std::size_t i = 0; i < in_reg_1; ++i) {
        const auto source = opcodes[4 + out_reg + in_reg_2 + i];
        data_tensors.push_back(ps->_ir[source]);
    }

    for (std::size_t i = 0; i < in_reg_2; ++i) {
        const auto source = opcodes[4 + out_reg + i];
        data_tensors.push_back(ps->_gpr[source]);
    }

    torch::Tensor data = torch::stack(data_tensors).transpose(0, 1);
    torch::Tensor output = torch::mish(torch::nn::functional::linear(data, weight, bias)).transpose(0, 1);

    for (std::size_t i = 0; i < out_reg; ++i) {
        const auto source = 4 + i;
        ps->_gpr[opcodes[source]].set_data(output[static_cast<long>(i)]);
    }
}

void mz::ftci::instruction::DBIMLINEARIN::update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    // compute parameters
    const std::size_t in_reg_1 = std::max(static_cast<std::size_t>(std::abs(opcodes[0])) % (max_in_reg_1 + 1), static_cast<std::size_t>(0));
    const std::size_t in_reg_2 = std::max(static_cast<std::size_t>(std::abs(opcodes[1])) % (max_in_reg_2 + 1), static_cast<std::size_t>(0));
    const std::size_t out_reg = std::max(static_cast<std::size_t>(std::abs(opcodes[2])) % (max_out_reg + 1), static_cast<std::size_t>(1));

    // early return if there are no input nodes
    if (in_reg_1 + in_reg_2 == 0) return;

    std::vector<std::tuple<std::vector<int64_t>, std::vector<int64_t>>> ranges;
    ranges.reserve(in_reg_1 + in_reg_2);

    for (std::size_t i = 0; i < in_reg_1; ++i) {
        const auto source = opcodes[4 + out_reg + in_reg_2 + i];
        ranges.push_back(ps->_ir[source].get_range());
    }

    for (std::size_t i = 0; i < in_reg_2; ++i) {
        const auto source = opcodes[4 + out_reg + i];
        ranges.push_back(ps->_gpr[source].get_range());
    }

    const storage::index_range intersection = mz::ftci::utils::range::intersection(ranges);

    for (std::size_t i = 0; i < out_reg; ++i) {
        const auto destination = opcodes[4 + i];
        ps->_gpr[destination].set_range(intersection);
    }
}

void mz::ftci::instruction::DBIMLINEARIN::update_statistics(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const std::size_t in_reg_1 = std::max(static_cast<std::size_t>(std::abs(opcodes[0])) % (max_in_reg_1 + 1), static_cast<std::size_t>(0));
    const std::size_t in_reg_2 = std::max(static_cast<std::size_t>(std::abs(opcodes[1])) % (max_in_reg_2 + 1), static_cast<std::size_t>(0));
    const std::size_t out_reg = std::max(static_cast<std::size_t>(std::abs(opcodes[2])) % (max_out_reg + 1), static_cast<std::size_t>(1));

    const std::size_t total_memory = ((in_reg_1 + in_reg_2) * out_reg) + out_reg;

    // early return if there are no input nodes
    if (in_reg_1 + in_reg_2 == 0) return;

    ps->stats.increment(mz::ftci::interpreter::statistics::type::input_register_access, static_cast<double>(in_reg_1));
    ps->stats.increment(mz::ftci::interpreter::statistics::type::external_memory_access, static_cast<double>(total_memory));
}

std::size_t mz::ftci::instruction::DBIMLINEARIN::memory_budget() const {
    return ((max_in_reg_1 + max_in_reg_2) * max_out_reg) + max_out_reg;
}
