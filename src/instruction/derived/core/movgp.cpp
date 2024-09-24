#include "../../../../include/ftci/instruction/derived/core/movgp.hpp"

void mz::ftci::instruction::MOVGP::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) {
    const auto destination = opcodes[ps->pc++];
    const auto source = opcodes[ps->pc++];
    ps->_gpr[destination] = ps->_gpr[source];
}
