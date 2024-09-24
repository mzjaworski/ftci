#include "../../../../include/ftci/instruction/derived/condition/sge.hpp"

void mz::ftci::instruction::SGE::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) {
    const auto lhs = opcodes[ps->pc++];
    const auto rhs = opcodes[ps->pc++];

    const torch::Tensor comparison = torch::ge(ps->_gpr[lhs], ps->_gpr[rhs]);
    ps->sr.condition_flag = torch::any(comparison).to(torch::kCPU).item<bool>();
}
