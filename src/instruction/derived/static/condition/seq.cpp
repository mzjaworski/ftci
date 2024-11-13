#include "../../../../../include/ftci/instruction/derived/static/condition/seq.hpp"
#include "../../../../../include/ftci/utils/range.hpp"

void mz::ftci::instruction::SEQ::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const auto lhs = opcodes[0];
    const auto rhs = opcodes[1];

    // as logical ranges of both ranges might not fully overlap we have to find maximum overlap and check condition on it
    const auto& common_range = mz::ftci::utils::range::intersection<int64_t>({ps->_gpr[lhs].get_range(), ps->_gpr[rhs].get_range()});
    const torch::Tensor comparison = torch::isclose(ps->_gpr[lhs].get_data(common_range), ps->_gpr[rhs].get_data(common_range));

    ps->sr.condition_flag = torch::any(comparison).to(torch::kCPU).item<bool>();
}
