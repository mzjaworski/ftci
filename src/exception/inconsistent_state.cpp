#include "../../include/ftci/exception/inconsistent_state.hpp"

mz::ftci::exception::inconsistent_state::inconsistent_state(const std::string& what): std::runtime_error(what) {}
