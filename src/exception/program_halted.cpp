#include "../../include/ftci/exception/program_halted.hpp"

mz::ftci::exception::program_halted::program_halted(): std::runtime_error("HALT") {}
