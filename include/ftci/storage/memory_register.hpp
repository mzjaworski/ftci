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

    class memory_register {
        public:
            memory_register(const torch::Tensor& memory, const std::string& name);
            memory_register(const memory_register& other);

            /**
             * Prints memory content of the register
             */
            std::string dump() const;

            /**
             * Updates memory of this register, this way we can use this class like torch::Tensor in many contexts
             * @param data
             */
            memory_register& operator=(const torch::Tensor& data);

            /**
             * Updates memory of this register, this way we can use this class like torch::Tensor in many contexts
             * @param data
             */
            memory_register& operator=(const memory_register& data);

            /**
             * casts register to its underlying memory, this way we can use this class like torch::Tensor in many contexts
             */
            operator torch::Tensor() const;

            /**
             * Getter for torch::Tensor (memory) data
             */
            torch::Tensor get_data(const std::optional<mz::ftci::storage::index_range>& range = {}) const;

            /**
             * Setter for torch::Tensor (memory) data
             * @param data
             */
            memory_register& set_data(const torch::Tensor& data, const std::optional<mz::ftci::storage::index_range>& range = {});

            /**
             * Getter for valid data range data (indices)
             */
            const mz::ftci::storage::index_range& get_range() const;

            /**
             * Setter for valid data range data (indices)
             * @param data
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
