#ifndef FTCI_INSTRUCTIONS_HPP
#define FTCI_INSTRUCTIONS_HPP

// activation function instructions
#include "instruction/derived/activation/celu.hpp"
#include "instruction/derived/activation/elu.hpp"
#include "instruction/derived/activation/gelu.hpp"
#include "instruction/derived/activation/hardshrink.hpp"
#include "instruction/derived/activation/hardsigmoid.hpp"
#include "instruction/derived/activation/hardswish.hpp"
#include "instruction/derived/activation/hardtanh.hpp"
#include "instruction/derived/activation/leakyrelu.hpp"
#include "instruction/derived/activation/logsigmoid.hpp"
#include "instruction/derived/activation/mish.hpp"
#include "instruction/derived/activation/prelu.hpp"
#include "instruction/derived/activation/relu.hpp"
#include "instruction/derived/activation/relu6.hpp"
#include "instruction/derived/activation/rrelu.hpp"
#include "instruction/derived/activation/selu.hpp"
#include "instruction/derived/activation/sigmoid.hpp"
#include "instruction/derived/activation/silu.hpp"
#include "instruction/derived/activation/softplus.hpp"
#include "instruction/derived/activation/softshrink.hpp"
#include "instruction/derived/activation/softsign.hpp"
#include "instruction/derived/activation/tanhshrink.hpp"
#include "instruction/derived/activation/threshold.hpp"

// arithmetic instructions
#include "instruction/derived/arithmetic/abs.hpp"
#include "instruction/derived/arithmetic/add.hpp"
#include "instruction/derived/arithmetic/bisyminv.hpp"
#include "instruction/derived/arithmetic/bisymlog.hpp"
#include "instruction/derived/arithmetic/div.hpp"
#include "instruction/derived/arithmetic/exp.hpp"
#include "instruction/derived/arithmetic/exp2.hpp"
#include "instruction/derived/arithmetic/ln.hpp"
#include "instruction/derived/arithmetic/log1p.hpp"
#include "instruction/derived/arithmetic/log2.hpp"
#include "instruction/derived/arithmetic/log10.hpp"
#include "instruction/derived/arithmetic/mod.hpp"
#include "instruction/derived/arithmetic/mul.hpp"
#include "instruction/derived/arithmetic/mulinv.hpp"
#include "instruction/derived/arithmetic/neg.hpp"
#include "instruction/derived/arithmetic/pow.hpp"
#include "instruction/derived/arithmetic/sqrt.hpp"
#include "instruction/derived/arithmetic/sub.hpp"

// branching instructions
#include "instruction/derived/branch/je.hpp"
#include "instruction/derived/branch/jne.hpp"

// conditional instructions
#include "instruction/derived/condition/aeq.hpp"
#include "instruction/derived/condition/age.hpp"
#include "instruction/derived/condition/agt.hpp"
#include "instruction/derived/condition/ale.hpp"
#include "instruction/derived/condition/alt.hpp"
#include "instruction/derived/condition/seq.hpp"
#include "instruction/derived/condition/sge.hpp"
#include "instruction/derived/condition/sgt.hpp"
#include "instruction/derived/condition/sle.hpp"
#include "instruction/derived/condition/slt.hpp"

// core instructions required by the system to operate effectively
#include "instruction/derived/core/noop.hpp"
#include "instruction/derived/core/halt.hpp"
#include "instruction/derived/core/movcns.hpp"
#include "instruction/derived/core/movgp.hpp"
#include "instruction/derived/core/movin.hpp"
#include "instruction/derived/core/movout.hpp"
#include "instruction/derived/core/accin.hpp"
#include "instruction/derived/core/accout.hpp"

// logic instructions
#include "instruction/derived/logic/bxor.hpp"
#include "instruction/derived/logic/lxor.hpp"

// neural instructions
#include "instruction/derived/neural/casualconv1d.hpp"
#include "instruction/derived/neural/gru.hpp"
#include "instruction/derived/neural/linear.hpp"
#include "instruction/derived/neural/lstm.hpp"
#include "instruction/derived/neural/rnn.hpp"

// statistic instructions
#include "instruction/derived/statistic/mean.hpp"
#include "instruction/derived/statistic/median.hpp"
#include "instruction/derived/statistic/std.hpp"
#include "instruction/derived/statistic/var.hpp"

// trigonometric instructions
#include "instruction/derived/trigonometric/cos.hpp"
#include "instruction/derived/trigonometric/cosh.hpp"
#include "instruction/derived/trigonometric/sin.hpp"
#include "instruction/derived/trigonometric/sinh.hpp"
#include "instruction/derived/trigonometric/tan.hpp"
#include "instruction/derived/trigonometric/tanh.hpp"

// remaining instructions
#include "instruction/derived/argmax.hpp"
#include "instruction/derived/argmin.hpp"
#include "instruction/derived/max.hpp"
#include "instruction/derived/min.hpp"

#endif
