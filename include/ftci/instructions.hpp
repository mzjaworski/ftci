#ifndef FTCI_INSTRUCTIONS_HPP
#define FTCI_INSTRUCTIONS_HPP

// ----------------------------------------------- static instructions ---------------------------------------------- //

// activation function instructions
#include "instruction/derived/static/activation/celu.hpp"
#include "instruction/derived/static/activation/elu.hpp"
#include "instruction/derived/static/activation/gelu.hpp"
#include "instruction/derived/static/activation/hardshrink.hpp"
#include "instruction/derived/static/activation/hardsigmoid.hpp"
#include "instruction/derived/static/activation/hardswish.hpp"
#include "instruction/derived/static/activation/hardtanh.hpp"
#include "instruction/derived/static/activation/leakyrelu.hpp"
#include "instruction/derived/static/activation/logsigmoid.hpp"
#include "instruction/derived/static/activation/mish.hpp"
#include "instruction/derived/static/activation/prelu.hpp"
#include "instruction/derived/static/activation/relu.hpp"
#include "instruction/derived/static/activation/relu6.hpp"
#include "instruction/derived/static/activation/rrelu.hpp"
#include "instruction/derived/static/activation/selu.hpp"
#include "instruction/derived/static/activation/sigmoid.hpp"
#include "instruction/derived/static/activation/silu.hpp"
#include "instruction/derived/static/activation/softplus.hpp"
#include "instruction/derived/static/activation/softshrink.hpp"
#include "instruction/derived/static/activation/softsign.hpp"
#include "instruction/derived/static/activation/tanhshrink.hpp"
#include "instruction/derived/static/activation/threshold.hpp"

// arithmetic instructions
#include "instruction/derived/static/arithmetic/abs.hpp"
#include "instruction/derived/static/arithmetic/add.hpp"
#include "instruction/derived/static/arithmetic/bisyminv.hpp"
#include "instruction/derived/static/arithmetic/bisymlog.hpp"
#include "instruction/derived/static/arithmetic/div.hpp"
#include "instruction/derived/static/arithmetic/exp.hpp"
#include "instruction/derived/static/arithmetic/exp2.hpp"
#include "instruction/derived/static/arithmetic/ln.hpp"
#include "instruction/derived/static/arithmetic/log1p.hpp"
#include "instruction/derived/static/arithmetic/log2.hpp"
#include "instruction/derived/static/arithmetic/log10.hpp"
#include "instruction/derived/static/arithmetic/mod.hpp"
#include "instruction/derived/static/arithmetic/mul.hpp"
#include "instruction/derived/static/arithmetic/mulinv.hpp"
#include "instruction/derived/static/arithmetic/neg.hpp"
#include "instruction/derived/static/arithmetic/pow.hpp"
#include "instruction/derived/static/arithmetic/sqrt.hpp"
#include "instruction/derived/static/arithmetic/sub.hpp"

// branching instructions
#include "instruction/derived/static/branch/je.hpp"
#include "instruction/derived/static/branch/jne.hpp"

// conditional instructions
#include "instruction/derived/static/condition/aeq.hpp"
#include "instruction/derived/static/condition/age.hpp"
#include "instruction/derived/static/condition/agt.hpp"
#include "instruction/derived/static/condition/ale.hpp"
#include "instruction/derived/static/condition/alt.hpp"
#include "instruction/derived/static/condition/seq.hpp"
#include "instruction/derived/static/condition/sge.hpp"
#include "instruction/derived/static/condition/sgt.hpp"
#include "instruction/derived/static/condition/sle.hpp"
#include "instruction/derived/static/condition/slt.hpp"

// core instructions required by the system to operate effectively
#include "instruction/derived/static/core/noop.hpp"
#include "instruction/derived/static/core/halt.hpp"
#include "instruction/derived/static/core/movcns.hpp"
#include "instruction/derived/static/core/movgp.hpp"
#include "instruction/derived/static/core/movin.hpp"
#include "instruction/derived/static/core/movout.hpp"
#include "instruction/derived/static/core/accin.hpp"
#include "instruction/derived/static/core/accout.hpp"

// logic instructions
#include "instruction/derived/static/logic/bxor.hpp"
#include "instruction/derived/static/logic/lxor.hpp"

// neural instructions
#include "instruction/derived/static/neural/casualconv1d.hpp"
#include "instruction/derived/static/neural/gru.hpp"
#include "instruction/derived/static/neural/linear.hpp"
#include "instruction/derived/static/neural/lstm.hpp"
#include "instruction/derived/static/neural/rnn.hpp"

// statistic instructions
#include "instruction/derived/static/statistic/mean.hpp"
#include "instruction/derived/static/statistic/median.hpp"
#include "instruction/derived/static/statistic/std.hpp"
#include "instruction/derived/static/statistic/var.hpp"

// trigonometric instructions
#include "instruction/derived/static/trigonometric/cos.hpp"
#include "instruction/derived/static/trigonometric/cosh.hpp"
#include "instruction/derived/static/trigonometric/sin.hpp"
#include "instruction/derived/static/trigonometric/sinh.hpp"
#include "instruction/derived/static/trigonometric/tan.hpp"
#include "instruction/derived/static/trigonometric/tanh.hpp"

// remaining instructions
#include "instruction/derived/static/argmax.hpp"
#include "instruction/derived/static/argmin.hpp"
#include "instruction/derived/static/max.hpp"
#include "instruction/derived/static/min.hpp"

// ---------------------------------------------- dynamic instructions ---------------------------------------------- //

// activation function instructions
#include "instruction/derived/dynamic/activation/dmish.hpp"
#include "instruction/derived/dynamic/activation/dsmish.hpp"
#include "instruction/derived/dynamic/activation/dheaviside.hpp"
#include "instruction/derived/dynamic/activation/dsheaviside.hpp"
#include "instruction/derived/dynamic/activation/drelu.hpp"
#include "instruction/derived/dynamic/activation/dsigmoid.hpp"
#include "instruction/derived/dynamic/activation/dselu.hpp"
#include "instruction/derived/dynamic/activation/dsselu.hpp"
#include "instruction/derived/dynamic/activation/dsrelu.hpp"
#include "instruction/derived/dynamic/activation/dssigmoid.hpp"
#include "instruction/derived/dynamic/activation/dsoftsign.hpp"
#include "instruction/derived/dynamic/activation/dssoftsign.hpp"

// arithmetic function instructions
#include "instruction/derived/dynamic/arithmetic/dabs.hpp"
#include "instruction/derived/dynamic/arithmetic/dsabs.hpp"
#include "instruction/derived/dynamic/arithmetic/dbisymlog.hpp"
#include "instruction/derived/dynamic/arithmetic/dsbisymlog.hpp"
#include "instruction/derived/dynamic/arithmetic/dgaussian.hpp"
#include "instruction/derived/dynamic/arithmetic/dsgaussian.hpp"
#include "instruction/derived/dynamic/arithmetic/dmulinv.hpp"
#include "instruction/derived/dynamic/arithmetic/dsmulinv.hpp"
#include "instruction/derived/dynamic/arithmetic/dneg.hpp"
#include "instruction/derived/dynamic/arithmetic/dsneg.hpp"

// core instructions required by the system to operate effectively
#include "instruction/derived/dynamic/core/daccin.hpp"
#include "instruction/derived/dynamic/core/daccout.hpp"
#include "instruction/derived/dynamic/core/dbilinearin.hpp"
#include "instruction/derived/dynamic/core/dmbilinearin.hpp"
#include "instruction/derived/dynamic/core/dsbilinearin.hpp"
#include "instruction/derived/dynamic/core/dsmbilinearin.hpp"
#include "instruction/derived/dynamic/core/dtbilinearin.hpp"
#include "instruction/derived/dynamic/core/drbilinearin.hpp"
#include "instruction/derived/dynamic/core/dbimlinearin.hpp"
#include "instruction/derived/dynamic/core/dbimcasualconv1din.hpp"
#include "instruction/derived/dynamic/core/dbirnnin.hpp"
#include "instruction/derived/dynamic/core/dbimlinearinaccout.hpp"
#include "instruction/derived/dynamic/core/dbimcasualconv1dinaccout.hpp"
#include "instruction/derived/dynamic/core/dbitlinearinaccout.hpp"
#include "instruction/derived/dynamic/core/dbitcasualconv1dinaccout.hpp"
#include "instruction/derived/dynamic/core/dbirnninaccout.hpp"
#include "instruction/derived/dynamic/core/dlinearin.hpp"
#include "instruction/derived/dynamic/core/dslinearin.hpp"
#include "instruction/derived/dynamic/core/dsmlinearin.hpp"
#include "instruction/derived/dynamic/core/dtlinearin.hpp"
#include "instruction/derived/dynamic/core/drlinearin.hpp"
#include "instruction/derived/dynamic/core/dlinearout.hpp"
#include "instruction/derived/dynamic/core/dlinearaccout.hpp"
#include "instruction/derived/dynamic/core/dslinearout.hpp"
#include "instruction/derived/dynamic/core/dtlinearout.hpp"
#include "instruction/derived/dynamic/core/drlinearout.hpp"
#include "instruction/derived/dynamic/core/dmovgp.hpp"
#include "instruction/derived/dynamic/core/dmovin.hpp"
#include "instruction/derived/dynamic/core/dmovout.hpp"

// neural instructions
#include "instruction/derived/dynamic/neural/dcasualconv1d.hpp"
#include "instruction/derived/dynamic/neural/dscasualconv1d.hpp"
#include "instruction/derived/dynamic/neural/dsmcasualconv1d.hpp"
#include "instruction/derived/dynamic/neural/dgru.hpp"
#include "instruction/derived/dynamic/neural/dsgru.hpp"
#include "instruction/derived/dynamic/neural/dlinear.hpp"
#include "instruction/derived/dynamic/neural/dslinear.hpp"
#include "instruction/derived/dynamic/neural/dsmlinear.hpp"
#include "instruction/derived/dynamic/neural/dtlinear.hpp"
#include "instruction/derived/dynamic/neural/drlinear.hpp"
#include "instruction/derived/dynamic/neural/dlstm.hpp"
#include "instruction/derived/dynamic/neural/dslstm.hpp"
#include "instruction/derived/dynamic/neural/drnn.hpp"
#include "instruction/derived/dynamic/neural/dsrnn.hpp"

// trigonometric instructions
#include "instruction/derived/dynamic/trigonometric/dcos.hpp"
#include "instruction/derived/dynamic/trigonometric/dscos.hpp"
#include "instruction/derived/dynamic/trigonometric/dsin.hpp"
#include "instruction/derived/dynamic/trigonometric/dssin.hpp"
#include "instruction/derived/dynamic/trigonometric/dtanh.hpp"
#include "instruction/derived/dynamic/trigonometric/dstanh.hpp"

#endif
