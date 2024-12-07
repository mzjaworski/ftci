#include "../../../../../include/ftci/instruction/derived/static/neural/linear.hpp"
#include "../../../../../include/ftci/utils/range.hpp"

mz::ftci::instruction::LINEAR::LINEAR(const std::size_t in_reg, const std::size_t out_reg):
    instruction(in_reg + out_reg), in_reg(in_reg), out_reg(out_reg) {
    bias_start_offset = in_reg * out_reg;
}

void mz::ftci::instruction::LINEAR::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const torch::Tensor memory = ps->_dst.get_data().index(at::indexing::TensorIndex{static_cast<long>(ps->stats.get(mz::ftci::interpreter::statistics::type::instructions_executed))});
    const torch::Tensor weight = memory.narrow(0, 0, static_cast<long>(bias_start_offset)).view({static_cast<long>(out_reg), static_cast<long>(in_reg)});
    const torch::Tensor bias = memory.narrow(0, static_cast<long>(bias_start_offset), static_cast<long>(out_reg));

    std::vector<torch::Tensor> data_tensors;
    data_tensors.reserve(in_reg);

    for (std::size_t i = 0; i < in_reg; ++i)
        data_tensors.push_back(ps->_gpr[opcodes[out_reg + i]].get_data());

    torch::Tensor data = torch::stack(data_tensors).transpose_(0, 1);
    data = torch::nn::functional::linear(data, weight, bias).transpose_(0, 1);

    for (std::size_t i = 0; i < out_reg; ++i)
        ps->_gpr[opcodes[i]].set_data(data[static_cast<long>(i)]);
}

void mz::ftci::instruction::LINEAR::update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    std::vector<std::tuple<std::vector<int64_t>, std::vector<int64_t>>> ranges;
    ranges.reserve(in_reg);

    for (std::size_t i = 0; i < in_reg; ++i)
        ranges.push_back(ps->_gpr[opcodes[out_reg + i]].get_range());

    const storage::index_range intersection = mz::ftci::utils::range::intersection(ranges);

    for (std::size_t i = 0; i < out_reg; ++i)
        ps->_gpr[opcodes[i]].set_range(intersection);
}

void mz::ftci::instruction::LINEAR::update_statistics(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>&) {
    const std::size_t total_memory = (in_reg * out_reg) + out_reg;
    ps->stats.increment(mz::ftci::interpreter::statistics::type::external_memory_access, static_cast<double>(total_memory));
}

std::size_t mz::ftci::instruction::LINEAR::memory_budget() const {
    return (in_reg * out_reg) + out_reg;
}
