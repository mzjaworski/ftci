//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

/**
 * @mainpage c++ reference
 *
 * include `<ftci/ftci.hpp>` to run a program on tensor inputs. use
 * @ref mz::ftci::interpreter::context "context" to register instructions and
 * execute a program. the returned
 * @ref mz::ftci::interpreter::program_state "program state" holds the outputs,
 * working registers, and execution counters.
 *
 * derive from @ref mz::ftci::instruction::instruction "instruction" to add
 * an operation of your own.
 */

/**
 * @file
 * @brief public entry point for the ftci c++ api.
 *
 * include `<ftci/ftci.hpp>` to access the interpreter context and the built in
 * instruction declarations.
 * @see mz::ftci::interpreter::context
 */

#ifndef FTCI_FTCI_HPP
#define FTCI_FTCI_HPP

#include "interpreter/context.hpp"
#include "instructions.hpp"

#endif
