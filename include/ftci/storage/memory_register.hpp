//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

#ifndef FTCI_MEMORY_REGISTER_HPP
#define FTCI_MEMORY_REGISTER_HPP

#include "index_range.hpp"
#include <string>

namespace mz::ftci::storage {

    /**
     * @brief stores a named tensor and its valid index range.
     *
     * the valid range is metadata used by instructions. get_data() returns
     * the full tensor by default, and set_data() writes the full tensor by default.
     */
    class memory_register {
        public:
            /**
             * @brief stores the supplied tensor handle and records its full index range.
             * @param memory initial tensor, whose shape determines the initial range
             * @param name label used when displaying the register
             */
            memory_register(const torch::Tensor& memory, const std::string& name);
            /**
             * @brief copies a register with its own tensor storage.
             * @param other register to copy, including its name and valid range
             */
            memory_register(const memory_register& other);

            /**
             * @brief formats the register name, valid range, and tensor as text.
             * @return the formatted register contents
             */
            std::string dump() const;

            /**
             * @brief writes tensor values into the register.
             * @param data tensor to write
             * @return this register
             */
            memory_register& operator=(const torch::Tensor& data);

            /**
             * @brief writes values from another register into this register.
             * @param data register whose tensor to read
             * @return this register
             */
            memory_register& operator=(const memory_register& data);

            /**
             * @brief reads the full tensor using get_data().
             * @return a tensor view of the stored data
             */
            operator torch::Tensor() const;

            /**
             * @brief reads all or part of the stored tensor.
             * @param range optional index range to read
             * @return a tensor slice, using the full storage shape by default
             * @throws std::invalid_argument if the requested range lies outside the tensor
             * @throws std::runtime_error if the range dimensionality differs from the tensor rank
             */
            torch::Tensor get_data(const std::optional<mz::ftci::storage::index_range>& range = {}) const;

            /**
             * @brief writes values to all or part of the stored tensor.
             * @param data tensor values to write
             * @param range optional index range to replace
             * @return this register
             * @throws std::invalid_argument if the requested range lies outside the tensor
             * @throws std::runtime_error if the range dimensionality differs from the tensor rank
             *
             * applies the slice assignment to a clone of the current tensor, then
             * stores that tensor in the register.
             */
            memory_register& set_data(const torch::Tensor& data, const std::optional<mz::ftci::storage::index_range>& range = {});

            /**
             * @brief returns the valid index range associated with the tensor.
             * @return reference to the recorded inclusive bounds
             */
            const mz::ftci::storage::index_range& get_range() const;

            /**
             * @brief records the valid range as metadata for later instructions.
             * @param range valid bounds to associate with the register
             * @return this register
             */
            memory_register& set_range(const mz::ftci::storage::index_range& range);

        private:
            // core data
            torch::Tensor memory;
            std::string name;

            // stores valid range
            mz::ftci::storage::index_range input_range;
            // TODO add interval arithmetic related types

    };

}

#endif
