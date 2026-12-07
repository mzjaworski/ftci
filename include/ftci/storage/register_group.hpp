//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

#ifndef FTCI_REGISTER_GROUP_HPP
#define FTCI_REGISTER_GROUP_HPP

#include "memory_register.hpp"
#include <functional>

namespace mz::ftci::storage {

    class register_group {
        public:
            explicit register_group(const size_t number_of_registers, const std::function<memory_register()>& factory_function);
            register_group(const register_group& other);
            virtual ~register_group() = default;

            /**
            * Deep copies content of this register group
            */
            register_group& operator=(const register_group& other);

            /**
             * Fetches register mapped to given index
             * @param index
             */
            memory_register& operator[](const size_t index);

            /**
             * Fetches register mapped to given index
             * @param index
             */
            memory_register& operator[](const std::floating_point auto index) {
                const size_t casted_index = std::round(std::abs(index));
                return (*this)[casted_index];
            }

            /**
             * Returns all managed registers
             */
            const std::vector<memory_register>& get_all() const;

            /**
             * Prints memory content of the registers
             */
            std::string dump() const;

        protected:
            std::vector<memory_register> registers;

    };

}

#endif
