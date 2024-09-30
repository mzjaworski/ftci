#ifndef PROGRAM_STATE_HPP
#define PROGRAM_STATE_HPP

#include "../storage/register_group.hpp"
#include "../storage/status_registers.hpp"
#include "../msc/counter.hpp"

namespace mz::ftci::interpreter {

    struct program_state {
        mz::ftci::storage::register_group _ir;
        mz::ftci::storage::register_group _or;
        mz::ftci::storage::register_group _gpr;
        mz::ftci::storage::status_registers sr;
        mz::ftci::msc::counter pc;
        mz::ftci::msc::counter ic;
    };

}

#endif
