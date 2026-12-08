//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

/**
 * @file
 * @brief collects the built in instruction declarations.
 *
 * includes the dense, windowed, convolutional, and recurrent instructions.
 * register the instructions a program uses with
 * @ref mz::ftci::interpreter::context::add_instruction "add_instruction()".
 */

#ifndef FTCI_INSTRUCTIONS_HPP
#define FTCI_INSTRUCTIONS_HPP

#include "instruction/derived/causal_conv1d.hpp"
#include "instruction/derived/dense.hpp"
#include "instruction/derived/window_dense.hpp"
#include "instruction/derived/step_window_dense.hpp"
#include "instruction/derived/split_window_dense.hpp"
#include "instruction/derived/step_dense.hpp"
#include "instruction/derived/range_dense.hpp"
#include "instruction/derived/window_rnn.hpp"

#endif
