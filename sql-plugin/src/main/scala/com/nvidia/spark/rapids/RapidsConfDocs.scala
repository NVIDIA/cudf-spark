/*
 * Copyright (c) 2026, NVIDIA CORPORATION.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package com.nvidia.spark.rapids

import java.io.{File, FileOutputStream}

/**
 * Generates the configuration documentation, including the per-operator enable settings that
 * `GpuOverrides` registers. It stays in `sql-plugin` so that `RapidsConf` remains root-safe.
 */
object RapidsConfDocs {
  private def printSectionHeader(category: String): Unit =
    ConsoleOutput.writeLine(s"\n### $category")

  private def printToggleHeader(category: String): Unit = {
    printSectionHeader(category)
    ConsoleOutput.writeLine("Name | Description | Default Value | Notes | Since Version")
    ConsoleOutput.writeLine("-----|-------------|---------------|-------|--------------")
  }

  private def printToggleHeaderWithSqlFunction(category: String): Unit = {
    printSectionHeader(category)
    ConsoleOutput.writeLine(
      "Name | SQL Function(s) | Description | Default Value | Notes | Since Version")
    ConsoleOutput.writeLine(
      "-----|-----------------|-------------|---------------|-------|--------------")
  }

  def help(asTable: Boolean = false): Unit = {
    helpCommon(asTable)
    helpAdvanced(asTable)
  }

  def helpCommon(asTable: Boolean = false): Unit = {
    if (asTable) {
      ConsoleOutput.writeLine("---")
      ConsoleOutput.writeLine("layout: page")
      ConsoleOutput.writeLine("title: Configuration")
      ConsoleOutput.writeLine("nav_order: 4")
      ConsoleOutput.writeLine("---")
      MarkdownUtils.printApacheSparkVersion("RapidsConfDocs.helpCommon")
      // scalastyle:off line.size.limit
      ConsoleOutput.writeLine("""# NVIDIA cuDF plugin for Apache Spark Configuration
        |The following is the list of options that `rapids-plugin-4-spark` supports.
        |
        |On startup use: `--conf [conf key]=[conf value]`. For example:
        |
        |```
        |${SPARK_HOME}/bin/spark-shell --jars cudf-spark_2.12-27.02.0-SNAPSHOT-cuda12.jar \
        |--conf spark.plugins=com.nvidia.spark.SQLPlugin \
        |--conf spark.cudf.sql.concurrentGpuTasks=2
        |```
        |
        |At runtime use: `spark.conf.set("[conf key]", [conf value])`. For example:
        |
        |```
        |scala> spark.conf.set("spark.cudf.sql.concurrentGpuTasks", 2)
        |```
        |
        | All configs can be set on startup, but some configs, especially for shuffle, will not
        | work if they are set at runtime. Please check the column of "Applicable at" to see
        | when the config can be set. "Startup" means only valid on startup, "Runtime" means
        | valid on both startup and runtime.
        |
        |The "Since Version" column shows the first cuDF plugin release known to support
        |the config. "Unreleased" means the config exists on this branch but is not in a tagged
        |release yet. "Unknown" means the metadata has not been recorded yet.
        |
        |## Configuration Namespace
        |
        |`spark.cudf.*` is the canonical namespace for cuDF plugin configuration. The corresponding
        |`spark.rapids.*` names are deprecated compatibility aliases. When both names of the same
        |configuration are set, the `spark.cudf.*` value takes precedence. Spark's generic
        |`spark.conf.get` and `spark.conf.unset` APIs continue to operate on the literal name that
        |was set; alias resolution occurs when the cuDF plugin reads the configuration.
        |""".stripMargin)
      // scalastyle:on line.size.limit
      ConsoleOutput.writeLine("\n## General Configuration\n")
      ConsoleOutput.writeLine(
        "Name | Description | Default Value | Applicable at | Since Version")
      ConsoleOutput.writeLine(
        "-----|-------------|--------------|---------------|--------------")
    } else {
      ConsoleOutput.writeLine("Commonly Used cuDF plugin Configs:")
    }
    val allConfs = RapidsConf.documentedConfs
    val outputConfs = allConfs.filter(_.isCommonlyUsed)
    outputConfs.sortBy(_.key).foreach(_.help(asTable))
    if (asTable) {
      // scalastyle:off line.size.limit
      ConsoleOutput.writeLine("""
        |For more advanced configs, please refer to the [NVIDIA cuDF plugin for Apache Spark Advanced Configuration](./additional-functionality/advanced_configs.md) page.
        |""".stripMargin)
      // scalastyle:on line.size.limit
    }
  }

  def helpAdvanced(asTable: Boolean = false): Unit = {
    if (asTable) {
      ConsoleOutput.writeLine("---")
      ConsoleOutput.writeLine("layout: page")
      // print advanced configuration
      ConsoleOutput.writeLine("title: Advanced Configuration")
      ConsoleOutput.writeLine("parent: Additional Functionality")
      ConsoleOutput.writeLine("nav_order: 10")
      ConsoleOutput.writeLine("---")
      MarkdownUtils.printApacheSparkVersion("RapidsConfDocs.helpAdvanced")
      // scalastyle:off line.size.limit
      ConsoleOutput.writeLine("""# NVIDIA cuDF plugin for Apache Spark Advanced Configuration
        |Most users will not need to modify the configuration options listed below.
        |They are documented here for completeness and advanced usage.
        |
        |The following configuration options are supported by the cuDF plugin.
        |
        |The "Since Version" column shows the first cuDF plugin release known to support
        |the config. "Unreleased" means the config exists on this branch but is not in a tagged
        |release yet. "Unknown" means the metadata has not been recorded yet.
        |
        |For commonly used configurations and examples of setting options, please refer to the
        |[NVIDIA cuDF plugin for Apache Spark Configuration](../configs.md) page.
        |""".stripMargin)
      // scalastyle:on line.size.limit
      ConsoleOutput.writeLine("\n## Advanced Configuration\n")

      ConsoleOutput.writeLine(
        "Name | Description | Default Value | Applicable at | Since Version")
      ConsoleOutput.writeLine(
        "-----|-------------|--------------|---------------|--------------")
    } else {
      ConsoleOutput.writeLine("Advanced cuDF Plugin Configs:")
    }
    val allConfs = RapidsConf.documentedConfs
    val outputConfs = allConfs.filterNot(_.isCommonlyUsed)
    outputConfs.sortBy(_.key).foreach(_.help(asTable))
    if (asTable) {
      ConsoleOutput.writeLine("")
      // scalastyle:off line.size.limit
      ConsoleOutput.writeLine("""## Supported GPU Operators and Fine Tuning
        |The cuDF plugin can be configured to enable or disable specific
        |GPU accelerated expressions.  Enabled expressions are candidates for GPU execution. If the
        |expression is configured as disabled, the accelerator plugin will not attempt replacement,
        |and it will run on the CPU.
        |
        |Please leverage the [`spark.cudf.sql.explain`](#sql.explain) setting to get
        |feedback from the plugin as to why parts of a query may not be executing on the GPU.
        |
        |**NOTE:** Setting
        |[`spark.cudf.sql.incompatibleOps.enabled=true`](#sql.incompatibleOps.enabled)
        |will enable all the settings in the table below which are not enabled by default due to
        |incompatibilities.""".stripMargin)
      // scalastyle:on line.size.limit

      printToggleHeaderWithSqlFunction("Expressions\n")
    }
    GpuOverrides.expressions.values.toSeq.sortBy(_.tag.toString).foreach { rule =>
      val sqlFunctions =
        ConfHelper.getSqlFunctionsForClass(rule.tag.runtimeClass).map(_.mkString(", "))

      // this is only for formatting, this is done to ensure the table has a column for a
      // row where there isn't a SQL function
      rule.confHelp(asTable, Some(sqlFunctions.getOrElse(" ")))
    }
    if (asTable) {
      printToggleHeader("Execution\n")
    }
    GpuOverrides.execs.values.toSeq.sortBy(_.tag.toString).foreach(_.confHelp(asTable))
    if (asTable) {
      printToggleHeader("Commands\n")
    }
    GpuOverrides.commonRunnableCmds.values.toSeq.sortBy(_.tag.toString).foreach(_.confHelp(asTable))
    if (asTable) {
      printToggleHeader("Scans\n")
    }
    GpuOverrides.scans.values.toSeq.sortBy(_.tag.toString).foreach(_.confHelp(asTable))
    if (asTable) {
      printToggleHeader("Partitioning\n")
    }
    GpuOverrides.parts.values.toSeq.sortBy(_.tag.toString).foreach(_.confHelp(asTable))
  }

  def main(args: Array[String]): Unit = {
    // Include the configs in PythonConfEntries
    com.nvidia.spark.rapids.python.PythonConfEntries.init()
    val configs = new FileOutputStream(new File(args(0)))
    Console.withOut(configs) {
      Console.withErr(configs) {
        helpCommon(true)
      }
    }
    val advanced = new FileOutputStream(new File(args(1)))
    Console.withOut(advanced) {
      Console.withErr(advanced) {
        helpAdvanced(true)
      }
    }
  }
}
