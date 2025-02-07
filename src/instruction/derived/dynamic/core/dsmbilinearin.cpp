#include "../../../../../include/ftci/instruction/derived/dynamic/core/dsmbilinearin.hpp"
#include "../../../../../include/ftci/utils/range.hpp"

mz::ftci::instruction::DSMBILINEARIN::DSMBILINEARIN(const std::size_t max_in_reg_1, const std::size_t max_in_reg_2, const std::size_t max_out_reg):
    instruction(7), max_in_reg_1(max_in_reg_1), max_in_reg_2(max_in_reg_2), max_out_reg(max_out_reg) {}

void mz::ftci::instruction::DSMBILINEARIN::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {

    // compute parameters
    const std::size_t in_reg_1 = std::max(static_cast<std::size_t>(std::abs(opcodes[0])) % (max_in_reg_1 + 1), static_cast<std::size_t>(1));
    const std::size_t in_reg_1_start = static_cast<std::size_t>(std::abs(opcodes[1]));
    const std::size_t in_reg_1_end = in_reg_1_start + in_reg_1;

    const std::size_t in_reg_2 = std::max(static_cast<std::size_t>(std::abs(opcodes[2])) % (max_in_reg_2 + 1), static_cast<std::size_t>(1));
    const std::size_t in_reg_2_start = static_cast<std::size_t>(std::abs(opcodes[3]));
    const std::size_t in_reg_2_end = in_reg_2_start + in_reg_2;

    const std::size_t out_reg = std::max(static_cast<std::size_t>(std::abs(opcodes[4])) % (max_out_reg + 1), static_cast<std::size_t>(1));
    const std::size_t out_reg_start = static_cast<std::size_t>(std::abs(opcodes[5]));

    const std::size_t bias_start_offset = in_reg_1 * in_reg_2 * out_reg;

    const torch::Tensor memory = ps->_dst[opcodes[6]];
    const torch::Tensor weight = memory.narrow(0, 0, static_cast<long>(bias_start_offset)).view({static_cast<long>(out_reg), static_cast<long>(in_reg_1), static_cast<long>(in_reg_2)});
    const torch::Tensor bias = memory.narrow(0, static_cast<long>(bias_start_offset), static_cast<long>(out_reg));

    std::vector<torch::Tensor> data_tensors_1;
    std::vector<torch::Tensor> data_tensors_2;

    data_tensors_1.reserve(in_reg_1);
    data_tensors_2.reserve(in_reg_2);

    for (std::size_t i = in_reg_1_start; i < in_reg_1_end; ++i) {
        data_tensors_1.push_back(ps->_ir[i]);
    }

    for (std::size_t i = in_reg_2_start; i < in_reg_2_end; ++i) {
        data_tensors_2.push_back(ps->_gpr[i]);
    }

    torch::Tensor data_1 = torch::stack(data_tensors_1).transpose(0, 1);
    torch::Tensor data_2 = torch::stack(data_tensors_2).transpose(0, 1);
    torch::Tensor output = torch::mish(torch::nn::functional::bilinear(data_1, data_2, weight, bias)).transpose(0, 1);

    for (std::size_t i = 0; i < out_reg; ++i) {
        ps->_gpr[out_reg_start + i].set_data(output[static_cast<long>(i)]);
    }
}

void mz::ftci::instruction::DSMBILINEARIN::update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    // compute parameters
    const std::size_t in_reg_1 = std::max(static_cast<std::size_t>(std::abs(opcodes[0])) % (max_in_reg_1 + 1), static_cast<std::size_t>(1));
    const std::size_t in_reg_1_start = static_cast<std::size_t>(std::abs(opcodes[1]));
    const std::size_t in_reg_1_end = in_reg_1_start + in_reg_1;

    const std::size_t in_reg_2 = std::max(static_cast<std::size_t>(std::abs(opcodes[2])) % (max_in_reg_2 + 1), static_cast<std::size_t>(1));
    const std::size_t in_reg_2_start = static_cast<std::size_t>(std::abs(opcodes[3]));
    const std::size_t in_reg_2_end = in_reg_2_start + in_reg_2;

    const std::size_t out_reg = std::max(static_cast<std::size_t>(std::abs(opcodes[4])) % (max_out_reg + 1), static_cast<std::size_t>(1));
    const std::size_t out_reg_start = static_cast<std::size_t>(std::abs(opcodes[5]));

    std::vector<std::tuple<std::vector<int64_t>, std::vector<int64_t>>> ranges;
    ranges.reserve(in_reg_1 + in_reg_2);

    for (std::size_t i = in_reg_1_start; i < in_reg_1_end; ++i) {
        ranges.push_back(ps->_ir[i].get_range());
    }

    for (std::size_t i = in_reg_2_start; i < in_reg_2_end; ++i) {
        ranges.push_back(ps->_gpr[i].get_range());
    }

    const storage::index_range intersection = mz::ftci::utils::range::intersection(ranges);

    for (std::size_t i = 0; i < out_reg; ++i) {
        ps->_gpr[out_reg_start + i].set_range(intersection);
    }
}

void mz::ftci::instruction::DSMBILINEARIN::update_statistics(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const std::size_t in_reg_1 = std::max(static_cast<std::size_t>(std::abs(opcodes[0])) % (max_in_reg_1 + 1), static_cast<std::size_t>(1));
    const std::size_t in_reg_2 = std::max(static_cast<std::size_t>(std::abs(opcodes[2])) % (max_in_reg_2 + 1), static_cast<std::size_t>(1));
    const std::size_t out_reg = std::max(static_cast<std::size_t>(std::abs(opcodes[4])) % (max_out_reg + 1), static_cast<std::size_t>(1));

    const std::size_t total_memory = (in_reg_1 * in_reg_2 * out_reg) + out_reg;

    ps->stats.increment(mz::ftci::interpreter::statistics::type::input_register_access, static_cast<double>(in_reg_1));
    ps->stats.increment(mz::ftci::interpreter::statistics::type::external_memory_access, static_cast<double>(total_memory));
}

std::size_t mz::ftci::instruction::DSMBILINEARIN::memory_budget() const {
    return (max_in_reg_1 * max_in_reg_2 * max_out_reg) + max_out_reg;
}
