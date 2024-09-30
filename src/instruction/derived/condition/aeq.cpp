#include "../../../../include/ftci/instruction/derived/condition/aeq.hpp"

void mz::ftci::instruction::AEQ::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const auto lhs = opcodes[0];
    const auto rhs = opcodes[1];

    const torch::Tensor comparison = torch::isclose(ps->_gpr[lhs], ps->_gpr[rhs]);
    ps->sr.condition_flag = torch::all(comparison).to(torch::kCPU).item<bool>();
}