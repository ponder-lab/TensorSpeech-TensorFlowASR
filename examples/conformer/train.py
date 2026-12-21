# Copyright 2020 Huy Le Nguyen (@usimarit)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import fire
import math
import timeit
from tensorflow_asr.utils import env_util

logger = env_util.setup_environment()
import tensorflow as tf

from tensorflow_asr.configs.config import Config
from tensorflow_asr.helpers import featurizer_helpers, dataset_helpers
from tensorflow_asr.models.transducer.conformer import Conformer
from tensorflow_asr.optimizers.schedules import TransformerSchedule
from scripts.utils import write_csv


DEFAULT_YAML = os.path.join(os.path.abspath(os.path.dirname(__file__)), "config.yml")


class ExcludeFromTiming(tf.keras.callbacks.Callback):
    """Runs a callback unchanged and adds the time its hooks take to a holder.

    The training callbacks save checkpoints, back up the training state and write summaries; that
    time is excluded from the timing. Everything is forwarded to the wrapped callback, including
    the attributes Keras reads to decide which hooks to call and how to pass their logs, so the
    wrapped callback is called as it would be on its own.
    """

    def __init__(self, callback, elapsed):
        super().__init__()
        self.callback = callback
        self.elapsed = elapsed
        self._supports_tf_logs = getattr(callback, "_supports_tf_logs", False)
        self._chief_worker_only = getattr(callback, "_chief_worker_only", None)

    def _timed(self, hook, *args, **kwargs):
        hook_time = timeit.default_timer()
        result = hook(*args, **kwargs)
        self.elapsed[0] += timeit.default_timer() - hook_time
        return result

    def set_params(self, params):
        super().set_params(params)
        self.callback.set_params(params)

    def set_model(self, model):
        super().set_model(model)
        self._timed(self.callback.set_model, model)

    def _implements_train_batch_hooks(self):
        return self.callback._implements_train_batch_hooks()

    def _implements_test_batch_hooks(self):
        return self.callback._implements_test_batch_hooks()

    def _implements_predict_batch_hooks(self):
        return self.callback._implements_predict_batch_hooks()

    def on_batch_begin(self, batch, logs=None):
        self._timed(self.callback.on_batch_begin, batch, logs=logs)

    def on_batch_end(self, batch, logs=None):
        self._timed(self.callback.on_batch_end, batch, logs=logs)

    def on_epoch_begin(self, epoch, logs=None):
        self._timed(self.callback.on_epoch_begin, epoch, logs=logs)

    def on_epoch_end(self, epoch, logs=None):
        self._timed(self.callback.on_epoch_end, epoch, logs=logs)

    def on_train_batch_begin(self, batch, logs=None):
        self._timed(self.callback.on_train_batch_begin, batch, logs=logs)

    def on_train_batch_end(self, batch, logs=None):
        self._timed(self.callback.on_train_batch_end, batch, logs=logs)

    def on_test_batch_begin(self, batch, logs=None):
        self._timed(self.callback.on_test_batch_begin, batch, logs=logs)

    def on_test_batch_end(self, batch, logs=None):
        self._timed(self.callback.on_test_batch_end, batch, logs=logs)

    def on_predict_batch_begin(self, batch, logs=None):
        self._timed(self.callback.on_predict_batch_begin, batch, logs=logs)

    def on_predict_batch_end(self, batch, logs=None):
        self._timed(self.callback.on_predict_batch_end, batch, logs=logs)

    def on_train_begin(self, logs=None):
        self._timed(self.callback.on_train_begin, logs=logs)

    def on_train_end(self, logs=None):
        self._timed(self.callback.on_train_end, logs=logs)

    def on_test_begin(self, logs=None):
        self._timed(self.callback.on_test_begin, logs=logs)

    def on_test_end(self, logs=None):
        self._timed(self.callback.on_test_end, logs=logs)

    def on_predict_begin(self, logs=None):
        self._timed(self.callback.on_predict_begin, logs=logs)

    def on_predict_end(self, logs=None):
        self._timed(self.callback.on_predict_end, logs=logs)


def main(
    config: str = DEFAULT_YAML,
    tfrecords: bool = False,
    sentence_piece: bool = False,
    subwords: bool = True,
    bs: int = None,
    spx: int = 1,
    metadata: str = None,
    static_length: bool = False,
    devices: list = [0],
    mxp: bool = False,
    pretrained: str = None,
):
    tf.keras.backend.clear_session()
    tf.config.optimizer.set_experimental_options({"auto_mixed_precision": mxp})
    strategy = env_util.setup_strategy(devices)

    config = Config(config)

    speech_featurizer, text_featurizer = featurizer_helpers.prepare_featurizers(
        config=config,
        subwords=subwords,
        sentence_piece=sentence_piece,
    )

    train_dataset, eval_dataset = dataset_helpers.prepare_training_datasets(
        config=config,
        speech_featurizer=speech_featurizer,
        text_featurizer=text_featurizer,
        tfrecords=tfrecords,
        metadata=metadata,
    )

    if not static_length:
        speech_featurizer.reset_length()
        text_featurizer.reset_length()

    train_data_loader, eval_data_loader, global_batch_size = dataset_helpers.prepare_training_data_loaders(
        config=config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        strategy=strategy,
        batch_size=bs,
    )

    start_time = timeit.default_timer()
    skipped_time = 0

    with strategy.scope():
        conformer = Conformer(**config.model_config, vocabulary_size=text_featurizer.num_classes)
        conformer.make(speech_featurizer.shape, prediction_shape=text_featurizer.prepand_shape, batch_size=global_batch_size)
        if pretrained:
            conformer.load_weights(pretrained, by_name=True, skip_mismatch=True)
        io_time = timeit.default_timer()
        conformer.summary(line_length=100)
        skipped_time += timeit.default_timer() - io_time
        optimizer = tf.keras.optimizers.Adam(
            TransformerSchedule(
                d_model=conformer.dmodel,
                warmup_steps=config.learning_config.optimizer_config.pop("warmup_steps", 10000),
                max_lr=(0.05 / math.sqrt(conformer.dmodel)),
            ),
            **config.learning_config.optimizer_config
        )
        conformer.compile(
            optimizer=optimizer,
            experimental_steps_per_execution=spx,
            global_batch_size=global_batch_size,
            blank=text_featurizer.blank,
        )

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(**config.learning_config.running_config.checkpoint),
        tf.keras.callbacks.experimental.BackupAndRestore(config.learning_config.running_config.states_dir),
        tf.keras.callbacks.TensorBoard(**config.learning_config.running_config.tensorboard),
    ]
    # Time the callbacks' saves, backups and summary writes, to exclude them from the timing.
    callback_time = [0]
    callbacks = [ExcludeFromTiming(callback, callback_time) for callback in callbacks]

    conformer.fit(
        train_data_loader,
        epochs=config.learning_config.running_config.num_epochs,
        validation_data=eval_data_loader,
        callbacks=callbacks,
        steps_per_epoch=min(50, train_dataset.total_steps),  # bound for the corpus harness (bound trial)
        validation_steps=min(10, eval_dataset.total_steps) if eval_data_loader else None,
    )

    skipped_time += callback_time[0]
    time = timeit.default_timer() - start_time - skipped_time
    write_csv(
        __file__,
        epochs=config.learning_config.running_config.num_epochs,
        loss=conformer.history.history["loss"][-1],
        time=time,
    )


if __name__ == "__main__":
    fire.Fire(main)
