//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

#ifndef FTCI_PROGRAM_STATE_HPP
#define FTCI_PROGRAM_STATE_HPP

#include "../storage/register_group.hpp"
#include "../storage/status_registers.hpp"
#include "../msc/counter.hpp"
#include "statistics.hpp"

namespace mz::ftci::interpreter {

    /**
     * @brief holds the registers, counter, and statistics for a program run.
     *
     * instructions read and update this state. the program counter indexes
     * individual values in the opcode stream. the executed instruction count
     * in `stats` advances once per completed instruction.
     */
    struct program_state {
        mz::ftci::storage::register_group _ir; ///< input tensors read by instructions
        mz::ftci::storage::register_group _gpr; ///< working tensors shared between instructions
        mz::ftci::storage::register_group _or; ///< output tensors produced by the program
        mz::ftci::storage::register_group _dst; ///< data store rows for parameters or other data
        mz::ftci::storage::status_registers sr; ///< flags available to instructions
        mz::ftci::msc::counter pc; ///< position in the opcode stream
        mz::ftci::interpreter::statistics stats; ///< counters accumulated during execution
    };

}

#endif
