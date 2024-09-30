#include "../../../../include/ftci/instruction/derived/condition/sgt.hpp"

void mz::ftci::instruction::SGT::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const auto lhs = opcodes[0];
    const auto rhs = opcodes[1];

    const torch::Tensor comparison = torch::gt(ps->_gpr[lhs], ps->_gpr[rhs]);
    ps->sr.condition_flag = torch::any(comparison).to(torch::kCPU).item<bool>();
}
