#include "../../../../../include/ftci/instruction/derived/static/core/halt.hpp"
#include "../../../../../include/ftci/exception/program_halted.hpp"

void mz::ftci::instruction::HALT::execute(std::shared_ptr<mz::ftci::interpreter::program_state>, const std::span<const float>&) {
    throw mz::ftci::exception::program_halted();
}
