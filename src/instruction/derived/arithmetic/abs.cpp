#include "../../../../include/ftci/instruction/derived/arithmetic/abs.hpp"

void mz::ftci::instruction::ABS::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) {
     const auto destination = opcodes[ps->pc++];
     const auto source = opcodes[ps->pc++];
     ps->_gpr[destination] = torch::abs(ps->_gpr[source]);
}
