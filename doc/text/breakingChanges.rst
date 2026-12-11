
Breaking Changes
================

A more detailed version history can be found in the :doc:`changelog`.

BPReveal 7.x
------------

BPReveal 7.0.0
^^^^^^^^^^^^^^

When BPReveal 7.0.0 is released, the following breaking changes will occur:

1. :py:mod:`CrashQueue<bpreveal.internal.crashQueue>` will be removed, as will the
   ``QUEUE_TIMEOUT`` constant.
2. Using an importance hdf5 from before version 4.0.0 will now result in an
   error instead of a deprecation warning.
3. The value of ``useLegacyLogic`` in the :py:class:`Organism<bpreveal.gaOptimize.Organism>`
   and :py:class:`Population<bpreveal.gaOptimize.Population>`
   classes will default to ``False``.


BPReveal 6.x
------------

BPReveal 6.0.0
^^^^^^^^^^^^^^

When BPReveal 6.0.0 is released, the following breaking changes will occur:

1. The :py:mod:`showModel<bpreveal.showModel>` tool will be removed since it just
   wraps a single keras function call, and getting graphical output requires two
   rather large dependencies.
2. ``interpretPisaFasta`` and ``interpretPisaBed`` are old names for
   :py:mod:`interpretPisa<bpreveal.interpretPisa>`. They exist only as symlinks
   in the bin/ directory, and using them has emitted a warning since 4.0.0.
   In BPReveal 6.0.0, the symlinks will be removed.
3. ``makePredictionsFasta`` and ``makePredictionsBed`` are old names for makePredictions.
   They exist only as symlinks in the bin/ and src/ directory, and using them has emitted a
   warning since 4.1.1. The old names will be removed.
4. Not including a ``correct-receptive-field`` field in your config to interpretPisa will
   no longer issue a message - the correct receptive field will be applied by default.
5. If you want to get a tsv of seqlets from
   :py:mod:`motifSeqletCutoffs<bpreveal.motifSeqletCutoffs>`, you will need to provide a
   ``modisco-window`` parameter in the configuration json. Omitting this has issued
   a warning and generated invalid coordinate data since 4.1.3.
6. The ``plots.py`` module in the tools directory will be removed. Its replacement,
   ``plotting.py``, was introduced in 4.2.0 and is part of the main repository.
7. The ``addNoise`` tool will be removed. It turns out that it's not useful.
8. When doing PISA interpretation on a fasta, you must call the fasta
   ``fasta-file`` instead of ``sequence-fasta``. (Has emitted a warning
   since 4.0.0.)
9. :py:mod:`prepareBed<bpreveal.prepareBed>` will no longer accept a list of
   bigwigs without head information. The program currently spits out warnings
   when you do this, and these will become an error.
10. :py:mod:`lossWeights<bpreveal.tools.lossWeights>` will be removed. It is not needed
    now that we have adaptive loss weights, and it is buggy as of the Keras 3.0 update.


BPReveal 5.x
------------


BPReveal 5.3.0
^^^^^^^^^^^^^^

When BPReveal 5.3.0 was released, the following breaking changes occurred:

1. The ``descriptions`` dataset in interpretation h5 files now uses fixed-length strings
   and compression. If you're working with this dataset, you should load the whole thing
   into a list (or array) instead of indexing it directly.
2. The format of Query and Result in :py:mod:`interpretUtils<bpreveal.internal.interpretUtils>`
   were changed. Unless you were writing your own interpretation pipeline, this should not affect you.
3. A bug in the corruptor-application logic in
   :py:class:`Organism<bpreveal.gaOptimize.Organism>` was fixed. To apply old
   corruptor lists, set ``useLegacyLogic`` to ``True``. Since old corruptors
   could change their effects, it is now required to specify which logic type
   to use. Additionally, in the new logic the way corruptors are sorted has
   changed so that insertions maintain their order in the input (i.e., all
   insertions at a given position compare equal and the sort is stable.)
4. The ``randomSequence`` argument in :py:class:`Organism<bpreveal.gaOptimize.Organism>` and
   :py:class:`Population<bpreveal.gaOptimize.Population>` is now keyword-only.
5. The ushuffle library was rewritten in Fortran (with AI assistance), and it uses
   a new random number generator, so new shuffles will not be identical to old ones.
6. :py:func:`shuffleOHE<bpreveal.ushuffle.shuffleOHE>` now returns ``uint8`` arrays
   instead of ``int8``.
7. The functions in ``bpreveal.internal.libushuffle`` were renamed and take different
   arguments. Unless you called that library directly instead of going through
   :py:mod:`ushuffle<bpreveal.ushuffle>`, this does not affect you.
8. Attempting to use a slice that goes beyond the limits of your PISA data will now
   trigger an error. Has emitted a message since 5.1.0.
9. The ``start`` resize mode for prepareBed, which was always confusing and error-prone
   is gone entirely. Use ``none`` if you really know what you're doing.
10. Several of the schemas became stricter. For example, you now can't have
    ``revcomp-task-order`` with ``reverse-complement: false``. If this affects you,
    your config files were wrong to begin with.
11. It's possible when mixing two organisms that have deletions and insertions
    that the pool of corruptors isn't big enough to generate a child.
    This used to be an uncaught error, but now the ``mixed`` method returns ``False``.
12. Quite a lot changed behind the scenes regarding parallelism. Several functions
    now raise different exception types, and BPReveal now forces the use of the
    ``fork`` start method.
13. :py:mod:`shiftBigwigs<bpreveal.tools.shiftBigwigs>` had an off-by-one in its
    ``--mnase`` mode. This has been fixed so that it now matches
    :py:mod:`shiftPisa<bpreveal.tools.shiftPisa>`. ``shiftBigwigs`` also now
    correctly rejects specifying multiple mutually-exclusive command-line flags.
14. :py:mod:`metrics<bpreveal.metrics>` used to act funny when there were few
    regions, especially when NaN values were involved. It now acts seriously.
    Your metrics may change slightly.
15. BPReveal now uses python 3.14. You will need to rebuild your environment.
16. If you use :py:mod:`tools.slurm<bpreveal.tools.slurm>`, you need to create
    ``slurm/`` and ``logs/`` in your working directory before you create
    jobs.

BPReveal 5.2.3
^^^^^^^^^^^^^^

When BPReveal 5.2.3 was released, the following breaking change occurred:

1. When you specify a profile-loss-weight, the reported loss components in the logs
   and history JSON will be pre-multiplied by this weight. Previously, the reported
   loss was not scaled by the appropriate weight in the logs. (The behavior was,
   and remains, correct in the actual training, just the logs are affected).
2. Two breaking changes were made in Numpy, and this means that if you build a new
   environment with an earlier version of BPReveal, it will not work. Blame numpy.

BPReveal 5.2.1
^^^^^^^^^^^^^^
When BPReveal 5.2.1 was released, the following breaking changes occurred:

1. The :py:mod:`slurm<bpreveal.tools.slurm>` module will no longer let you
   set the environment name to ``ml``, since the BPReveal module on Cerebro
   is way old.
2. Specifying an input-length that is too long for a model used to cause
   a crash, but now causes the input to be automatically cropped to the
   correct size. Since this could cause invalid configurations to accidentally
   train successfully, the code emits a warning if this feature is triggered.

BPReveal 5.2.0
^^^^^^^^^^^^^^

When BPReveal 5.2.0 was released, the following breaking changes occurred:

1. A bug was fixed in :py:func:`metapeak<bpreveal.bedUtils.metapeak>`, which
   will cause the results to be different (and correct) now.
2. The names of the entry points to several of the CLI tools were changed to
   make them more consistent. Unless you were directly calling the entry
   points in your Python code, this will have no effect on you.

BPReveal 5.1.0
^^^^^^^^^^^^^^

When BPReveal 5.1.0 was released, the following breaking changes occurred.

1. If you provide a sequence that is longer than a model's ``input-length`` to
   :py:func:`easyPredict<bpreveal.utils.easyPredict>`, it used to crash with an
   invalid input size error. It will now make enough predictions to cover the
   whole sequence you provided and return a stitched profile. This will only be
   an issue if you were, for some reason, causing ``easyPredict()`` to crash
   and then catching that exception. For any sane use case, this will not cause
   a problem.
2. Quite a lot of refactoring was done inside interpretUtils. Importantly,
   FlatRunner and PisaRunner are now gone, they have been unified into a
   new class called InterpRunner that lets you use your own metric for shapping.
3. ``interpretUtils.py`` and ``shap.py`` were moved to the ``internal/`` directory
   since that's really where they belong.

BPReveal 5.0.0
^^^^^^^^^^^^^^

When BPReveal 5.0.0 was released, the following breaking changes occurred:

1. The first argument to
   :py:func:`models.transformationModel<bpreveal.models.transformationModel>`
   was renamed to get rid of a name collision that pylint gets upset about.
2. The ``correct-receptive-field`` flag in :py:mod:`interpretPisa<bpreveal.interpretPisa>`,
   introduced in 4.1.2, switched from being ``false`` by default to being ``true``
   by default. This fixes an off-by-one bug in how receptive field was calculated.
3. The ``dumpModiscoSeqlets`` tool was removed, since it's not useful.
4. BPReveal now uses Tensorflow 2.16 and Keras 3.0. This will cause some
   breaking changes. Models are saved on disk now using a ``.keras`` extension
   because Keras 3.0 enforces this.
5. Keras 3.0 only reports a whole-model loss instead of a per-output loss, which
   caused the names of the reported metrics to change. Instead of
   ``solo_logcounts_nanog_loss`` and ``solo_profile_nanog_loss``, these are now
   ``solo_logcounts_nanog_reweightable_mse`` and ``solo_profile_nanog_multinomial_nll``.
   Technically, these are now *metrics* and not *losses*, but that should make no
   difference in practice.
6. The shap code was further trimmed down. The names of the arguments to
   ``combine_mult_and_diffref`` were changed to camelCase to match the style of BPReveal.

BPReveal 4.x
------------

BPReveal 4.3.0
^^^^^^^^^^^^^^
1. Some of the arguments in :py:mod:`internal.plotUtils<bpreveal.internal.plotUtils>`
   were renamed to improve consistency.
2. The internal implementation of transformation models was changed so that they can
   be interpreted with shap. If you were messing with the internal layers in a
   transformation model, they're different now. If you're not probing at the internal
   layers, this will have no effect - the API is unchanged.

BPReveal 4.2.0
^^^^^^^^^^^^^^
1. BPReveal now uses tensorflow 2.16 and Python 3.12. It still uses the legacy
   Keras, though. If you were manually working with Keras, you will need to
   import ``tf_keras`` instead.
2. The tools.plots module has been retired. It has been replaced by
   :py:mod:`plotting<bpreveal.plotting>`, which exposes a semi-coherent API and has
   generally been cleaned way up. The old module now emits a warning, but it will stay
   around until at least version 6.0.0.
3. The names of the type variables in the :py:mod:`gaOptimise<bpreveal.gaOptimize>` were
   switched to UPPER_CASE to match the rest of the project. This should have no effect
   on user code.

BPReveal 4.1.4
^^^^^^^^^^^^^^
1. The shap code was replaced with the current release from upstream.
   This should not break anything unless you were doing something *really* weird.

BPReveal 4.1.3
^^^^^^^^^^^^^^
1. With the creation of the new :py:class:`Seqlet<bpreveal.motifUtils.Seqlet>` class,
   several arrays that used to be in the :py:class:`Pattern<bpreveal.motifUtils.Pattern>`
   class have been removed. If you were creating Patterns in your own code, you will need
   to instead refer to the seqlet arrays. No file formats are changed by this.


BPReveal 4.1.1
^^^^^^^^^^^^^^
1. The name of the counts head in a transformation model that uses bias counts
   changed from ``combined_log_counts`` to ``combined_logcounts``, which might
   possibly break some very obscure use case. This change was necessary to fix
   a couple bugs with :doc:`adaptive counts loss<countsLossReweighting>` and
   :py:mod:`showTrainingProgress<bpreveal.showTrainingProgress>`.

2. To allow the prediction script to work with very large bed files, some refactoring was
   done. This included moving functions to add metadata to hdf5 files into a new module,
   :py:mod:`internal.predictUtils<bpreveal.internal.predictUtils>`. If you were calling
   them from the old ``makePredictionsFasta.py`` module, they have moved.

3. A new library, libslide, has been added. You will need to re-run make (or reinstall
   the environment) to use it.

BPReveal 4.1.0
^^^^^^^^^^^^^^
The output format from training was totally re-written to be easier to use in log files.
A new tool, :py:mod:`showTrainingProgress<bpreveal.showTrainingProgress>` can be used to
get a nice view of your model's progress as it trains up.


BPReveal 4.0.2
^^^^^^^^^^^^^^

A few variables deep inside BPReveal were changed from snake_case to the
preferred style for BPReveal, camelCase. This should not have any effect unless
you were digging deep inside the code.

BPReveal 4.0.0
^^^^^^^^^^^^^^
The following breaking changes occurred when BPReveal 4.0.0 was released:

1. The chromosome list in the hdf5 files produced by
   :py:mod:`interpretFlat<bpreveal.interpretFlat>` stored chromosome
   information as strings, unlike all other output file formats. This changed
   so that chromosomes are numbered.
   :py:mod:`shapToBigwig<bpreveal.shapToBigwig>` and the motif scanning
   utilities now emit warnings if they detect an old-style importance hdf5.
   This will become an error in 7.0.0.
2. The adaptive loss algorithm required me to implement a custom mse loss. In
   3.6, I sneakily called it ``"mse"`` so you didn't have to add another custom
   object to scope when you load a new model. This loss will be renamed
   ``"reweightableMse"`` and you'll have to add it to the custom object scopes
   when you load a model. Since the full new loss includes a tensor that must
   be created beforehand, :py:mod:`losses<bpreveal.losses>` will include a
   dummy version that you can use to load, but not train, a model. See
   :doc:`countsLossReweighting` for the algorithm.

BPReveal 3.x
------------

BPReveal 3.6.0
^^^^^^^^^^^^^^

1. The :py:mod:`predictToBigwig<bpreveal.predictToBigwig>` script now averages the values in
   overlapping regions instead of taking the leftmost base.
   This may result in small changes in generated bigwigs.
2. In order to accommodate the adaptive loss algorithm
   (:doc:`countsLossReweighting`), some of the layer names in transformation
   models were changed. If you were depending on these layer names, I'm curious
   to know how you got yourself in that situation.

BPReveal 3.5.0
^^^^^^^^^^^^^^

1. BPReveal now uses Python 3.11, instead of 3.10. Users must re-build
   the ``libjaccard`` library for the new Python version.

BPReveal 3.0.0
^^^^^^^^^^^^^^
1. You must specify a ``"remove-overlaps"`` field in configuration files for
   :py:mod:`prepareBed<bpreveal.prepareBed>`.
2. ``cropdown`` layers were removed as an option for transformation models.
3. The transformation model configuration file calls the input length
   ``input-length`` instead of ``sequence-input-length``.

..
    Copyright 2022-2025 Charles McAnany. This file is part of BPReveal. BPReveal is free software: You can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 2 of the License, or (at your option) any later version. BPReveal is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details. You should have received a copy of the GNU General Public License along with BPReveal. If not, see <https://www.gnu.org/licenses/>.
