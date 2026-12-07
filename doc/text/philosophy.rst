Developer's Manifesto
=====================

Coding philosophy
-----------------

*   *Unum bene facito.* Make each program do one thing well. To do a new job, build afresh rather
    than complicate old programs by adding new features.
*   *Utenti crede, nisi certo erranti.* Trust the user. Don't add validity checks except for instances where you
    are certain that the user is making a mistake that will pass undetected.
*   *Exitus unius, initium ignoti.* Expect the output of every program to become the input to another,
    as yet unknown, program.
*   *Noli utentem interrogare.* Don't insist on interactive input.
*   *Nihil supervacui in exitu.* Don't clutter the output with extraneous information.
*   *Sed acta inquirenti pateant.* But do include logging messages that can be enabled for debugging.
*   *Expressum melius quam tacitum.* Explicit is better than implicit.
    Wherever possible, do not allow for defaults when a value is not
    specified. (Looking at you, MoDISco!)
    This rule is less important than backward-compatibility. When adding
    new features to existing programs, don't require users to generate
    new config files.
    Log when defaults are used.
*   *Non mare argumentorum, sed tabula.* For substantial programs, prefer configuration files over a sea of
    command-line arguments.
    Use JSON for all data that aren't (1.) bed files, (2.) bigwig files,
    (3.) fasta files, or (4.) potentially enormous
    (for large datasets, prefer hdf5.).
*   *Noli plus sapere quam oportet.* Don't be too clever.
    The code should use the standard idioms of the language, even if an
    operation could be completed in fewer characters or slightly more
    efficiently some other way.
*   *Celeritas quaestiones novas parit.* But performance matters.
    Write code that works fast enough that people can use it to ask new
    questions.
*   *Multae manus, nullus modus.* Use parallelism with wild abandon.
*   *Errores ne umquam taceant.* Errors should never pass silently.
*   *Singulis versibus denae explicationes.* One line of code is ten lines of documentation.
    The documentation consists of in-code comments, clear specifications
    (this documentation), tutorials, and the reference publication.
*   *Scripto pareat codex.* The documentation is the standard. Before writing code, write thorough
    and detailed descriptions of what the code does, what input it expects,
    what output it produces, and why. There is no "reference implementation".
*   *Quod vix explicatur, male cogitatum.* If the implementation is hard to explain, it's a bad idea.
*   *Firmis veteribusque tantum innitere.* Use only well-established and stable dependencies.
    Don't require specific versions of libraries, and only require packages
    that are truly essential.
*   *Utentium opera non frangimus.* WE DO NOT BREAK USERSPACE!
    Do not introduce backwards-incompatible changes unless they are necessary.
    If a configuration format changes, allow both old-style and new-style
    configurations so that existing code continues to work correctly.


Coding Standards
----------------

As of 4.1.0, BPReveal gets a perfect score from pylint, flake8, and pydocstyle.

The integration test includes coverage testing, and new features should always
be added to the integration test suite.

The unit tests are AI-generated and AI-maintained. They should not be seen
as authoritative, but rather as helpful checks during development.

BPReveal uses normal semantic versioning. Major versions may introduce
backwards-incompatible behavior to the CLI and any part of the API. Only
major versions can introduce backwards-incompatible changes to the structure
of files on disk.
Minor versions may introduce breaking changes only to parts of the API
that are not intended for external use. They may change the format of files
on disk, but these changes will be backwards-compatible.
Minor versions may also introduce breaking changes if the previous behavior
was a bug.
Patches are only for bug fixes.


Penance
-------

I have violated these principles in several cases, and I will admit my faults.

* I was too clever in implementing the interpreter. I should have kept
  config files as pure JSON and produced a much more limited interpreter
  for motif cutoff logic.
* My parallel architecture gets messy when child processes crash, and parents
  sometimes exited without error even though output files were invalid.
* I used different parallel architectures when I should have been consistent.
  Sometimes the main thread generates work, other times a separate generator
  thread does essentially the same thing.

..
    Copyright 2022-2025 Charles McAnany. This file is part of BPReveal. BPReveal is free software: You can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 2 of the License, or (at your option) any later version. BPReveal is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details. You should have received a copy of the GNU General Public License along with BPReveal. If not, see <https://www.gnu.org/licenses/>.
