#ifndef PROGRAM_STATE_HPP
#define PROGRAM_STATE_HPP

#include "../storage/input_registers.hpp"
#include "../storage/output_registers.hpp"
#include "../storage/general_purpose_registers.hpp"
#include "../storage/status_registers.hpp"
#include "../msc/counter.hpp"

namespace mz::ftci::interpreter {

    struct program_state {
        mz::ftci::storage::input_registers _ir;
        mz::ftci::storage::output_registers _or;
        mz::ftci::storage::general_purpose_registers _gpr;
        mz::ftci::storage::status_registers sr;
        mz::ftci::msc::counter pc;
        mz::ftci::msc::counter ic;
    };

}

#endif
