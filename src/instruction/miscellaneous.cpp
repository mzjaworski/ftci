#include "../../include/ftci/instruction/miscellaneous.hpp"
#include "../../include/ftci/exception/program_halted.hpp"

void mz::ftci::instruction::miscellaneous::NOOP::execute(std::shared_ptr<mz::ftci::interpreter::program_state>, const std::vector<float>&) {
    /* NOOP */
}

void mz::ftci::instruction::miscellaneous::HALT::execute(std::shared_ptr<mz::ftci::interpreter::program_state>, const std::vector<float>&) {
    throw mz::ftci::exception::program_halted();
}
