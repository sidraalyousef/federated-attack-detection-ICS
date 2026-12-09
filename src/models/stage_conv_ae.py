"""ConvAE for the by-stage split: the sensor layers stay on the client.

In ``split_clients_by_stage`` every client (S1, S2, S3, S4, S5+6) sees a
different number of channels, so only the layers whose shape does not depend
on the number of channels can be averaged. In :class:`~src.models.ConvAE`
exactly two layers touch the channels:

* ``encoder.0``: the first ``Conv1d`` (channels -> 64 filters)
* ``decoder.4``: the last ``Conv1d`` (64 filters -> channels)

``StageConvAE`` is the same network with those two layers marked *local*
(``local_prefixes``, see :mod:`src.models.params`). Everything in between (the
two stride-2 convolutions, the latent code and the two transposed
convolutions) is *shared*: FedAvg / FedProx average it across stages. This is
partial federated averaging (FedPer / LG-FedAvg style), like ``StageAE`` but
with the ConvAE used by diffc_psb, so time-split and stage-split results use
the same architecture.

    model = StageConvAE(n_features=client["train"].shape[1])
    keys = shared_keys(model)                    # sent to / averaged by the server
    local = local_keys(model)                    # encoder.0.*, decoder.4.*: stay on the client
"""
from __future__ import annotations

from .conv_ae import ConvAE


class StageConvAE(ConvAE):
    """:class:`ConvAE` whose first and last convolution (the sensor layers) are local."""

    local_prefixes = ("encoder.0", "decoder.4")
