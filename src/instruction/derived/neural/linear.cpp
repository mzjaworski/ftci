#include "../../../../include/ftci/instruction/derived/neural/linear.hpp"
#include "../../../../include/ftci/utils/range.hpp"

mz::ftci::instruction::LINEAR::LINEAR(std::size_t in_reg, std::size_t out_reg) : in_reg(in_reg), out_reg(out_reg) {
    bias_start_offset = in_reg * out_reg;
    bias_end_offset = (in_reg * out_reg) + out_reg;
}

void mz::ftci::instruction::LINEAR::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const torch::Tensor memory = ps->_dst.get_data().index(at::indexing::TensorIndex{static_cast<long>(static_cast<std::size_t>(ps->ic) - 1)});
    const torch::Tensor weight = memory.narrow(0, 0, bias_start_offset).view({out_reg, in_reg});
    const torch::Tensor bias = memory.narrow(0, bias_start_offset, out_reg);
    std::vector<torch::Tensor> data_tensors;

    for (int i = 0; i < in_reg; ++i)
        data_tensors.push_back(ps->_gpr[opcodes[out_reg + i]].get_data());

    auto data = torch::stack(data_tensors).transpose(0, 1);
    data = torch::nn::functional::linear(data, weight, bias).transpose(0, 1);

    for (int i = 0; i < out_reg; ++i)
        ps->_gpr[opcodes[i]].set_data(data[i]);
}

void mz::ftci::instruction::LINEAR::update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    std::vector<std::tuple<std::vector<int64_t>, std::vector<int64_t>>> ranges;

    for (int i = 0; i < in_reg; ++i)
        ranges.push_back(ps->_gpr[opcodes[out_reg + i]].get_range());

    const storage::index_range intersection = mz::ftci::utils::range::intersection(ranges);

    for (int i = 0; i < out_reg; ++i)
        ps->_gpr[opcodes[i]].set_range(intersection);
}

std::size_t mz::ftci::instruction::LINEAR::memory_budget() const {
    return (in_reg * out_reg) + out_reg;
}
