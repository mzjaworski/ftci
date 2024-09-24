#include "../../../../include/ftci/instruction/derived/condition/agt.hpp"

void mz::ftci::instruction::AGT::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) {
    const auto lhs = opcodes[ps->pc++];
    const auto rhs = opcodes[ps->pc++];

    const torch::Tensor comparison = torch::gt(ps->_gpr[lhs], ps->_gpr[rhs]);
    ps->sr.condition_flag = torch::all(comparison).to(torch::kCPU).item<bool>();
}
