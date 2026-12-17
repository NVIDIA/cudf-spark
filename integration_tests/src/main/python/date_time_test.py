# Copyright (c) 2020-2026, NVIDIA CORPORATION.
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

import re
import pytest
from asserts import assert_gpu_and_cpu_are_equal_collect, assert_gpu_fallback_collect, assert_gpu_and_cpu_error, assert_gpu_and_cpu_are_equal_sql
from conftest import is_utc, get_test_tz, is_databricks_runtime
from data_gen import *
from datetime import date, datetime, timezone
from dateutil import tz
from marks import allow_non_gpu, approximate_float, disable_ansi_mode, ignore_order, incompat, tz_sensitive_test
from pyspark.sql.types import *
from spark_session import with_cpu_session, is_before_spark_340, is_before_spark_350, is_before_spark_400, \
    is_spark_420_or_later, is_spark_500_or_later
import pyspark.sql.functions as f
from timezones import all_timezones, fixed_offset_timezones, fixed_offset_timezones_iana, variable_offset_timezones, variable_offset_timezones_iana

# Some operations only work in UTC specifically
non_utc_tz_allow = ['TruncTimestamp', 'MonthsBetween'] if not is_utc() else []
# Others work in all supported time zones

def timestamp_overflow_error_message(expected):
    if is_spark_500_or_later():
        return re.compile('overflow', re.IGNORECASE)
    return expected

# the last time that is configured to be supported by the GPU transition rules
last_supported_tz_time = datetime(2200, 12, 30, 23, 59, 59, 999999, tzinfo=timezone.utc)

tz_rules_date_gen = DateGen(end=date(2170,12,31))
tz_rules_date_n_time_gens = [tz_rules_date_gen, TimestampGen(end=last_supported_tz_time)]

# We only support literal intervals for TimeSub
vals = [(-584, 1563), (1943, 1101), (2693, 2167), (2729, 0), (44, 1534), (2635, 3319),
            (1885, -2828), (0, 2463), (932, 2286), (0, 0)]
@pytest.mark.parametrize('data_gen', vals, ids=idfn)
@allow_non_gpu(*non_utc_allow)
def test_timesub(data_gen):
    days, seconds = data_gen
    assert_gpu_and_cpu_are_equal_collect(
        # We are starting at year 0015 to make sure we don't go before year 0001 while doing TimeSub
        lambda spark: unary_op_df(spark, TimestampGen(start=datetime(15, 1, 1, tzinfo=timezone.utc)), seed=1)
            .selectExpr("a - (interval {} days {} seconds)".format(days, seconds)))

@pytest.mark.parametrize('data_gen', vals, ids=idfn)
@allow_non_gpu(*non_utc_allow)
def test_timeadd(data_gen):
    days, seconds = data_gen
    assert_gpu_and_cpu_are_equal_collect(
        # We are starting at year 0005 to make sure we don't go before year 0001
        # and beyond year 10000 while doing TimeAdd
        lambda spark: unary_op_df(spark, TimestampGen(start=datetime(5, 1, 1, tzinfo=timezone.utc), end=datetime(15, 1, 1, tzinfo=timezone.utc)), seed=1)
            .selectExpr("a + (interval {} days {} seconds)".format(days, seconds)))

@allow_non_gpu(*non_utc_allow)
def test_timeadd_daytime_column():
    gen_list = [
        # timestamp column max year is 1000
        ('t', TimestampGen(end=datetime(1000, 1, 1, tzinfo=timezone.utc))),
        # max days is 8000 year, so added result will not be out of range
        ('d', DayTimeIntervalGen(min_value=timedelta(days=0), max_value=timedelta(days=8000 * 365)))]
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: gen_df(spark, gen_list).selectExpr("t + d", "t + INTERVAL '1 02:03:04' DAY TO SECOND"))

@pytest.mark.skipif(is_before_spark_350(), reason='DayTimeInterval overflow check for seconds is not supported before Spark 3.5.0')
def test_interval_seconds_overflow_exception():
    err_message = 'outside range' if is_databricks_runtime() else 'IllegalArgumentException'
    assert_gpu_and_cpu_error(
        lambda spark : spark.sql(""" select cast("interval '10 01:02:69' day to second" as interval day to second) """).collect(),
        conf={},
        error_message=err_message)

@pytest.mark.parametrize('data_gen', vals, ids=idfn)
@allow_non_gpu(*non_utc_allow)
def test_timeadd_from_subquery(data_gen):

    def fun(spark):
        df = unary_op_df(spark, TimestampGen(start=datetime(5, 1, 1, tzinfo=timezone.utc), end=datetime(15, 1, 1, tzinfo=timezone.utc)), seed=1)
        df.createOrReplaceTempView("testTime")
        spark.sql("select a, ((select max(a) from testTime) + interval 1 day) as datePlus from testTime").createOrReplaceTempView("testTime2")
        return spark.sql("select * from testTime2 where datePlus > current_timestamp")

    assert_gpu_and_cpu_are_equal_collect(fun)

@pytest.mark.parametrize('data_gen', vals, ids=idfn)
@allow_non_gpu(*non_utc_allow)
def test_timesub_from_subquery(data_gen):

    def fun(spark):
        df = unary_op_df(spark, TimestampGen(start=datetime(5, 1, 1, tzinfo=timezone.utc), end=datetime(15, 1, 1, tzinfo=timezone.utc)), seed=1)
        df.createOrReplaceTempView("testTime")
        spark.sql("select a, ((select min(a) from testTime) - interval 1 day) as dateMinus from testTime").createOrReplaceTempView("testTime2")
        return spark.sql("select * from testTime2 where dateMinus < current_timestamp")

    assert_gpu_and_cpu_are_equal_collect(fun)


@disable_ansi_mode  # ANSI mode tested separately.
# Should specify `spark.sql.legacy.interval.enabled` to test `DateAddInterval` after Spark 3.2.0,
# refer to https://issues.apache.org/jira/browse/SPARK-34896
# [SPARK-34896][SQL] Return day-time interval from dates subtraction
# 1. Add the SQL config `spark.sql.legacy.interval.enabled` which will control when Spark SQL should use `CalendarIntervalType` instead of ANSI intervals.
@pytest.mark.parametrize('data_gen', vals, ids=idfn)
@allow_non_gpu(*non_utc_allow)
def test_dateaddinterval(data_gen):
    days, seconds = data_gen
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark : unary_op_df(spark, DateGen(start=date(200, 1, 1), end=date(800, 1, 1)), seed=1)
            .selectExpr('a + (interval {} days {} seconds)'.format(days, seconds),
            'a - (interval {} days {} seconds)'.format(days, seconds)),
        legacy_interval_enabled_conf)

# test add days(not specify hours, minutes, seconds, milliseconds, microseconds) in ANSI mode.
@pytest.mark.parametrize('data_gen', vals, ids=idfn)
@allow_non_gpu(*non_utc_allow)
def test_dateaddinterval_ansi(data_gen):
    days, _ = data_gen
    # only specify the `days`
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark : unary_op_df(spark, DateGen(start=date(200, 1, 1), end=date(800, 1, 1)), seed=1)
            .selectExpr('a + (interval {} days)'.format(days)),
        conf=copy_and_update(ansi_enabled_conf, legacy_interval_enabled_conf))

# Throws if add hours, minutes or seconds, milliseconds, microseconds to a date in ANSI mode
def test_dateaddinterval_ansi_exception():
    assert_gpu_and_cpu_error(
        # specify the `seconds`
        lambda spark : unary_op_df(spark, DateGen(start=date(200, 1, 1), end=date(800, 1, 1)), seed=1)
            .selectExpr('a + (interval {} days {} seconds)'.format(1, 5)).collect(),
        conf=copy_and_update(ansi_enabled_conf, legacy_interval_enabled_conf),
        error_message="IllegalArgumentException")

@pytest.mark.parametrize('data_gen', date_gens, ids=idfn)
def test_datediff(data_gen):
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark : binary_op_df(spark, data_gen).selectExpr(
            'datediff(a, b)',
            'datediff(\'2016-03-02\', b)',
            'datediff(date(null), b)',
            'datediff(a, date(null))',
            'datediff(a, \'2016-03-02\')'))

@allow_non_gpu(*non_utc_tz_allow)
def test_months_between_runtime_fallback():
    # We will do a CPU fallback during runtime for timezones with transitions during 
    # years > 2200 as described in https://github.com/NVIDIA/spark-rapids/issues/6840
    time_zone_gen = TimestampGen(tzinfo=tz.gettz(os.environ.get('TZ', 'UTC')))
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark : binary_op_df(spark, time_zone_gen).selectExpr('months_between(a, b, false)'))

@allow_non_gpu(*non_utc_tz_allow)
def test_months_between_tz_rules():
    time_zone_gen = TimestampGen(end=last_supported_tz_time, tzinfo=tz.gettz(os.environ.get('TZ', 'UTC')))
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark : binary_op_df(spark, time_zone_gen).selectExpr('months_between(a, b, false)'))

@allow_non_gpu(*non_utc_tz_allow)
def test_months_between_first_day():
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark : unary_op_df(spark, timestamp_gen).selectExpr('months_between(a, timestamp"2024-01-01", false)'))

@allow_non_gpu(*non_utc_tz_allow)
def test_months_between_last_day():
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark : unary_op_df(spark, timestamp_gen).selectExpr('months_between(a, timestamp"2023-12-31", false)'))

@allow_non_gpu(*non_utc_tz_allow)
@approximate_float()
def test_months_between_round_runtime_fallback():
    # We will do a CPU fallback during runtime for timezones with transitions during 
    # years > 2200 as described in https://github.com/NVIDIA/spark-rapids/issues/6840
    time_zone_gen = TimestampGen(tzinfo=tz.gettz(os.environ.get('TZ', 'UTC')))
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark : binary_op_df(spark, time_zone_gen).selectExpr('months_between(a, b, true)'))

@allow_non_gpu(*non_utc_tz_allow)
@approximate_float()
def test_months_between_round_tz_rules():
    time_zone_gen = TimestampGen(end=last_supported_tz_time, tzinfo=tz.gettz(os.environ.get('TZ', 'UTC')))
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark : binary_op_df(spark, time_zone_gen).selectExpr('months_between(a, b, true)'))

@allow_non_gpu(*non_utc_tz_allow)
@approximate_float()
def test_months_between_first_day_round():
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark : unary_op_df(spark, timestamp_gen).selectExpr('months_between(a, timestamp"2024-01-01", true)'))

@allow_non_gpu(*non_utc_tz_allow)
@approximate_float()
def test_months_between_last_day_round():
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark : unary_op_df(spark, timestamp_gen).selectExpr('months_between(a, timestamp"2023-12-31", true)'))

@pytest.mark.parametrize('time_zone', variable_offset_timezones_iana, ids=idfn)
def test_hour_tz_rules(time_zone):
    tz_timestamp_gen = TimestampGen(end=last_supported_tz_time, tzinfo=tz.gettz(time_zone))
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: unary_op_df(spark, tz_timestamp_gen).selectExpr('hour(a)'))

@pytest.mark.parametrize('time_zone', variable_offset_timezones_iana, ids=idfn)
def test_hour_tz_rules_runtime_fallback(time_zone):
    # We will do a CPU fallback during runtime for timezones with transitions during 
    # years > 2200 as described in https://github.com/NVIDIA/spark-rapids/issues/6840
    tz_timestamp_gen = TimestampGen(tzinfo=tz.gettz(time_zone))
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: unary_op_df(spark, tz_timestamp_gen).selectExpr('hour(a)'))

@pytest.mark.parametrize('time_zone', fixed_offset_timezones_iana, ids=idfn)
def test_hour_fixed_offset(time_zone):
    tz_timestamp_gen = TimestampGen(tzinfo=tz.gettz(time_zone))
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: unary_op_df(spark, tz_timestamp_gen).selectExpr('hour(a)'))

@pytest.mark.parametrize('time_zone', variable_offset_timezones_iana, ids=idfn)
def test_minute_tz_rules(time_zone):
    tz_timestamp_gen = TimestampGen(end=last_supported_tz_time, tzinfo=tz.gettz(time_zone))
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark : unary_op_df(spark, tz_timestamp_gen).selectExpr('minute(a)'))

@pytest.mark.parametrize('time_zone', variable_offset_timezones_iana, ids=idfn)
def test_minute_tz_rules_runtime_fallback(time_zone):
    # We will do a CPU fallback during runtime for timezones with transitions during 
    # years > 2200 as described in https://github.com/NVIDIA/spark-rapids/issues/6840
    tz_timestamp_gen = TimestampGen(tzinfo=tz.gettz(time_zone))
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark : unary_op_df(spark, tz_timestamp_gen).selectExpr('minute(a)'))

@pytest.mark.parametrize('time_zone', fixed_offset_timezones_iana, ids=idfn)
def test_minute_fixed_offset(time_zone):
    tz_timestamp_gen = TimestampGen(tzinfo=tz.gettz(time_zone))
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark : unary_op_df(spark, tz_timestamp_gen).selectExpr('minute(a)'))

@pytest.mark.parametrize('time_zone', variable_offset_timezones_iana, ids=idfn)
def test_second_tz_rules(time_zone):
    tz_timestamp_gen = TimestampGen(end=last_supported_tz_time, tzinfo=tz.gettz(time_zone))
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: unary_op_df(spark, tz_timestamp_gen).selectExpr('second(a)'))

@pytest.mark.parametrize('time_zone', variable_offset_timezones_iana, ids=idfn)
def test_second_tz_rules_runtime_fallback(time_zone):
    # We will do a CPU fallback during runtime for timezones with transitions during 
    # years > 2200 as described in https://github.com/NVIDIA/spark-rapids/issues/6840
    tz_timestamp_gen = TimestampGen(tzinfo=tz.gettz(time_zone))
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: unary_op_df(spark, tz_timestamp_gen).selectExpr('second(a)'))

@pytest.mark.parametrize('time_zone', fixed_offset_timezones_iana, ids=idfn)
def test_second_fixed_offset(time_zone):
    tz_timestamp_gen = TimestampGen(tzinfo=tz.gettz(time_zone))
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: unary_op_df(spark, tz_timestamp_gen).selectExpr('second(a)'))

def test_quarter():
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark : unary_op_df(spark, date_gen).selectExpr('quarter(a)'))

def test_weekday():
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark : unary_op_df(spark, date_gen).selectExpr('weekday(a)'))

def test_dayofweek():
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark : unary_op_df(spark, date_gen).selectExpr('dayofweek(a)'))

def test_last_day():
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark : unary_op_df(spark, date_gen).selectExpr('last_day(a)'))

# We have to set the upper/lower limit on IntegerGen so the date_add doesn't overflow
# Python uses proleptic gregorian date which extends Gregorian calendar as it always existed and
# always exist in future. When performing date_sub('0001-01-01', 1), it will blow up because python
# doesn't recognize dates before Jan 01, 0001. Samething with date_add('9999-01-01', 1), because
# python doesn't recognize dates after Dec 31, 9999. To get around this problem, we have limited the
# Integer value for days to stay within ~ 200 years or ~70000 days to stay within the legal limits
# python date
days_gen = [ByteGen(), ShortGen(), IntegerGen(min_val=-70000, max_val=70000, special_cases=[-70000, 7000,0,1,-1])]
@pytest.mark.parametrize('data_gen', days_gen, ids=idfn)
def test_dateadd(data_gen):
    string_type = to_cast_string(data_gen.data_type)
    assert_gpu_and_cpu_are_equal_collect(
            lambda spark : two_col_df(spark, DateGen(start=date(200, 1, 1), end=date(800, 1, 1)), data_gen)
                .selectExpr('date_add(a, b)',
               'date_add(date(\'2016-03-02\'), b)',
               'date_add(date(null), b)',
               'date_add(a, cast(null as {}))'.format(string_type),
               'date_add(a, cast(24 as {}))'.format(string_type)))

@pytest.mark.parametrize('data_gen', days_gen, ids=idfn)
def test_datesub(data_gen):
    string_type = to_cast_string(data_gen.data_type)
    assert_gpu_and_cpu_are_equal_collect(
            lambda spark : two_col_df(spark, DateGen(start=date(200, 1, 1), end=date(800, 1, 1)), data_gen)
                .selectExpr('date_sub(a, b)',
                'date_sub(date(\'2016-03-02\'), b)',
                'date_sub(date(null), b)',
                'date_sub(a, cast(null as {}))'.format(string_type),
                'date_sub(a, cast(24 as {}))'.format(string_type)))

# unix_timestamp(DateType) uses the session time zone when converting epoch days to Long micros.
# Java time zone offsets are bounded by +/-18 hours, so keep the output epoch day within
# [-106751990, 106751990]. DateGen() spans [-719162, 2932896].
to_unix_timestamp_days_gen = [
    ByteGen(),
    ShortGen(),
    IntegerGen(
        min_val=-106032828,
        max_val=103819094,
        special_cases=[-106032828, 103819094, 0, 1, -1])]
@pytest.mark.parametrize('data_gen', to_unix_timestamp_days_gen, ids=idfn)
@incompat
@allow_non_gpu(*non_utc_allow)
def test_dateadd_with_date_overflow(data_gen):
    string_type = to_cast_string(data_gen.data_type)
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark : two_col_df(spark, DateGen(),
           data_gen).selectExpr('unix_timestamp(date_add(a, b))',
           'unix_timestamp(date_add( date(\'2016-03-02\'), b))',
           'unix_timestamp(date_add(date(null), b))',
           'unix_timestamp(date_add(a, cast(null as {})))'.format(string_type),
           'unix_timestamp(date_add(a, cast(24 as {})))'.format(string_type)))

to_unix_timestamp_days_gen = [
    ByteGen(),
    ShortGen(),
    IntegerGen(
        max_val=106032828,
        min_val=-103819094,
        special_cases=[106032828, -103819094, 0, 1, -1])]
@pytest.mark.parametrize('data_gen', to_unix_timestamp_days_gen, ids=idfn)
@incompat
@allow_non_gpu(*non_utc_allow)
def test_datesub_with_date_overflow(data_gen):
    string_type = to_cast_string(data_gen.data_type)
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark : two_col_df(spark, DateGen(),
           data_gen).selectExpr('unix_timestamp(date_sub(a, b))',
           'unix_timestamp(date_sub( date(\'2016-03-02\'), b))',
           'unix_timestamp(date_sub(date(null), b))',
           'unix_timestamp(date_sub(a, cast(null as {})))'.format(string_type),
           'unix_timestamp(date_sub(a, cast(24 as {})))'.format(string_type)))

@pytest.mark.parametrize('data_gen', date_gens, ids=idfn)
def test_year(data_gen):
    assert_gpu_and_cpu_are_equal_collect(
            lambda spark : unary_op_df(spark, data_gen).select(f.year(f.col('a'))))

@pytest.mark.parametrize('data_gen', date_gens, ids=idfn)
def test_month(data_gen):
    assert_gpu_and_cpu_are_equal_collect(
            lambda spark : unary_op_df(spark, data_gen).select(f.month(f.col('a'))))

@pytest.mark.parametrize('data_gen', date_gens, ids=idfn)
def test_dayofmonth(data_gen):
    assert_gpu_and_cpu_are_equal_collect(
            lambda spark : unary_op_df(spark, data_gen).select(f.dayofmonth(f.col('a'))))

@pytest.mark.parametrize('data_gen', date_gens, ids=idfn)
def test_dayofyear(data_gen):
    assert_gpu_and_cpu_are_equal_collect(
            lambda spark : unary_op_df(spark, data_gen).select(f.dayofyear(f.col('a'))))

@pytest.mark.parametrize('data_gen', date_n_time_gens, ids=idfn)
@tz_sensitive_test
def test_unix_timestamp_runtime_fallback(data_gen):
    # We will do a CPU fallback during runtime for timezones with transitions during 
    # years > 2200 as described in https://github.com/NVIDIA/spark-rapids/issues/6840
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark : unary_op_df(spark, data_gen).select(f.unix_timestamp(f.col('a'))))

@pytest.mark.parametrize('data_gen', tz_rules_date_n_time_gens, ids=idfn)
@tz_sensitive_test
def test_unix_timestamp_tz_rules(data_gen):
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark : unary_op_df(spark, data_gen).select(f.unix_timestamp(f.col('a'))))


@pytest.mark.parametrize('ansi_enabled', [True, False], ids=['ANSI_ON', 'ANSI_OFF'])
@pytest.mark.parametrize('data_gen', date_n_time_gens, ids=idfn)
@allow_non_gpu(*non_utc_allow)
def test_to_unix_timestamp_runtime_fallback(data_gen, ansi_enabled):
    # We will do a CPU fallback during runtime for timezones with transitions during 
    # years > 2200 as described in https://github.com/NVIDIA/spark-rapids/issues/6840
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark : unary_op_df(spark, data_gen).selectExpr("to_unix_timestamp(a)"),
        conf = {'spark.sql.ansi.enabled': ansi_enabled})


@pytest.mark.parametrize('ansi_enabled', [True, False], ids=['ANSI_ON', 'ANSI_OFF'])
@pytest.mark.parametrize('data_gen', tz_rules_date_n_time_gens, ids=idfn)
def test_to_unix_timestamp_tz_rules(data_gen, ansi_enabled):
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark : unary_op_df(spark, data_gen).selectExpr("to_unix_timestamp(a)"),
        conf = {'spark.sql.ansi.enabled': ansi_enabled})

@pytest.mark.parametrize('time_zone', variable_offset_timezones_iana, ids=idfn)
def test_from_utc_timestamp_tz_rules(time_zone):
    tz_timestamp_gen = TimestampGen(end=last_supported_tz_time, tzinfo=timezone.utc)
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: unary_op_df(spark, tz_timestamp_gen).selectExpr(f'from_utc_timestamp(a, "{time_zone}")'))

@pytest.mark.parametrize('time_zone', variable_offset_timezones_iana, ids=idfn)
def test_from_utc_timestamp_tz_rules_runtime_fallback(time_zone):
    # We will do a CPU fallback during runtime for timezones with transitions during 
    # years > 2200 as described in https://github.com/NVIDIA/spark-rapids/issues/6840
    tz_timestamp_gen = TimestampGen(tzinfo=timezone.utc)
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: unary_op_df(spark, tz_timestamp_gen).selectExpr(f'from_utc_timestamp(a, "{time_zone}")'))

@pytest.mark.parametrize('time_zone', fixed_offset_timezones, ids=idfn)
def test_from_utc_timestamp_fixed_offset(time_zone):
    tz_timestamp_gen = TimestampGen(tzinfo=timezone.utc)
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: unary_op_df(spark, tz_timestamp_gen).selectExpr(f'from_utc_timestamp(a, "{time_zone}")'))

@pytest.mark.parametrize('time_zone', variable_offset_timezones, ids=idfn)
def test_from_utc_timestamp_dst_spring_forward(time_zone):
    # March 13, 2022 2:30 AM EDT doesn't exist due to DST spring forward
    # In Spark this will return the same result as 3:30 AM EDT
    # Test times around the spring forward time, including things like 2:30 AM
    start_time = datetime(2022, 3, 13, 1, 0, 0, 0, tzinfo=timezone.utc)
    end_time = datetime(2022, 3, 13, 4, 0, 0, 0, tzinfo=timezone.utc)
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: unary_op_df(spark, TimestampGen(start=start_time,end=end_time))\
            .select(f.from_utc_timestamp(f.col('a'), time_zone)))

@pytest.mark.parametrize('time_zone', variable_offset_timezones, ids=idfn)
def test_from_utc_timestamp_dst_spring_backward(time_zone):
    # November 6, 2022 1:30 AM EDT exists twice due to DST fall back
    # Test times around the spring forward time, including things like 1:30 AM
    start_time = datetime(2022, 11, 6, 0, 0, 0, 0, tzinfo=timezone.utc)
    end_time = datetime(2022, 11, 6, 3, 0, 0, 0, tzinfo=timezone.utc)
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: unary_op_df(spark, TimestampGen(start=start_time,end=end_time))\
            .select(f.from_utc_timestamp(f.col('a'), time_zone)))

@pytest.mark.parametrize('time_zone', variable_offset_timezones, ids=idfn)
def test_from_utc_timestamp_dst_leap_year(time_zone):
    # Check that Feb 29th (leap year) is handled correctly
    start_time = datetime(2024, 2, 28, 0, 0, 0, 0, tzinfo=timezone.utc)
    end_time = datetime(2024, 3, 2, 0, 0, 0, 0, tzinfo=timezone.utc)
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: unary_op_df(spark, TimestampGen(start=start_time,end=end_time))\
            .select(f.from_utc_timestamp(f.col('a'), time_zone)))

@allow_non_gpu('FromUTCTimestamp')
def test_unsupported_fallback_from_utc_timestamp():
    time_zone_gen = StringGen(pattern="UTC")
    assert_gpu_fallback_collect(
        lambda spark: gen_df(spark, [("a", timestamp_gen), ("tzone", time_zone_gen)]).selectExpr(
            "from_utc_timestamp(a, tzone)"),
        'FromUTCTimestamp')

@pytest.mark.parametrize('time_zone', variable_offset_timezones_iana, ids=idfn)
def test_to_utc_timestamp_tz_rules(time_zone):
    tz_timestamp_gen = TimestampGen(end=last_supported_tz_time, tzinfo=tz.gettz(time_zone))
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: unary_op_df(spark, tz_timestamp_gen).selectExpr(f'to_utc_timestamp(a, "{time_zone}")'))

@pytest.mark.parametrize('time_zone', variable_offset_timezones_iana, ids=idfn)
def test_to_utc_timestamp_tz_rules_runtime_fallback(time_zone):
    # We will do a CPU fallback during runtime for timezones with transitions during 
    # years > 2200 as described in https://github.com/NVIDIA/spark-rapids/issues/6840
    tz_timestamp_gen = TimestampGen(tzinfo=tz.gettz(time_zone))
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: unary_op_df(spark, tz_timestamp_gen).selectExpr(f'to_utc_timestamp(a, "{time_zone}")'))

@pytest.mark.parametrize('time_zone', fixed_offset_timezones_iana, ids=idfn)
def test_to_utc_timestamp_fixed_offset(time_zone):
    tz_timestamp_gen = TimestampGen(tzinfo=tz.gettz(time_zone))
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: unary_op_df(spark, tz_timestamp_gen).selectExpr(f'to_utc_timestamp(a, "{time_zone}")'))

# test from_utc_timestamp
# If `end_timestamp` is 2200 year, then generated timestamps are < 2200 year, will use GPU to compute both DST and non-DST timezones.
# If it has any generated timestamp is > 2200 year and timezone is DST, then `fallback` to CPU.
# The `fallback` means GPU operator invokes CPU to compute, not really fallback to CPU.
@pytest.mark.parametrize('time_zone', all_timezones, ids=idfn)
@pytest.mark.parametrize('end_timestamp', [last_supported_tz_time, None], ids=idfn)
def test_comprehensive_from_utc_timestamp(time_zone, end_timestamp):
    # if end = None, will use the default value
    tz_timestamp_gen = TimestampGen(end = end_timestamp, tzinfo=timezone.utc)
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: unary_op_df(spark, tz_timestamp_gen).selectExpr(f'from_utc_timestamp(a, "{time_zone}")'))

# test to_utc_timestamp
# If `end_timestamp` is 2200 year, then generated timestamps are < 2200 year, will use GPU to compute both DST and non-DST timezones.
# If it has any generated timestamp is > 2200 year and timezone is DST, then `fallback` to CPU.
# The `fallback` means GPU operator invokes CPU to compute, not really fallback to CPU.
@pytest.mark.parametrize('time_zone', all_timezones, ids=idfn)
@pytest.mark.parametrize('end_timestamp', [last_supported_tz_time, None], ids=idfn)
def test_comprehensive_to_utc_timestamp(time_zone, end_timestamp):
    # if end = None, will use the default value
    tz_timestamp_gen = TimestampGen(end=end_timestamp, tzinfo=tz.gettz(time_zone))
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: unary_op_df(spark, tz_timestamp_gen).selectExpr(f'to_utc_timestamp(a, "{time_zone}")'))

@allow_non_gpu('ToUTCTimestamp')
def test_unsupported_fallback_to_utc_timestamp():
    time_zone_gen = StringGen(pattern="UTC")
    assert_gpu_fallback_collect(
        lambda spark: gen_df(spark, [("a", timestamp_gen), ("tzone", time_zone_gen)]).selectExpr(
            "to_utc_timestamp(a, tzone)"),
        'ToUTCTimestamp')

@allow_non_gpu('FromUnixTime')
@pytest.mark.parametrize('data_gen', [long_gen], ids=idfn)
def test_unsupported_fallback_from_unixtime(data_gen):
    fmt_gen = StringGen(pattern="[M]")
    assert_gpu_fallback_collect(
        lambda spark: gen_df(spark, [("a", data_gen), ("fmt", fmt_gen)]).selectExpr(
            "from_unixtime(a, fmt)"),
        'FromUnixTime')


@pytest.mark.parametrize('invalid,fmt', [
    ('2021-01/01', 'yyyy-MM-dd'),
    ('2021/01-01', 'yyyy/MM/dd'),
    ('2024/5/6', 'yyyy/MM/dd'),
    ('2024/5/06', 'yyyy/MM/dd'),
    ('2024/05/6', 'yyyy/MM/dd'),
    ('2021/01', 'yyyy-MM'),
    ('2021-01', 'yyyy/MM'),
    ('01/02/201', 'dd/MM/yyyy'),
    ('2021-01-01 00:00', 'yyyy-MM-dd HH:mm:ss'),
    ('19224303 22:82:35', 'yyyy-MM-dd HH:mm:ss'),
    ('01#01', 'MM-dd'),
    ('01T01', 'MM/dd'),
    ('29-02', 'dd-MM'),  # 1970-02-29 is invalid
    ('01-01', 'dd/MM'),
    ('2021-01', 'MM/yyyy'),
    ('2021-01', 'MM-yyyy'),
    ('01-02-2022', 'MM/dd/yyyy'),
    ('99-01-2022', 'MM-dd-yyyy'),
], ids=idfn)
@pytest.mark.parametrize('parser_policy', ["CORRECTED", "EXCEPTION"], ids=idfn)
@pytest.mark.parametrize('operator', ["to_unix_timestamp", "unix_timestamp", "to_timestamp", "to_date"], ids=idfn)
def test_string_to_timestamp_functions_ansi_invalid(invalid, fmt, parser_policy, operator):
    sql = "{operator}(a, '{fmt}')".format(fmt=fmt, operator=operator)
    parser_policy_dic = {"spark.sql.legacy.timeParserPolicy": "{}".format(parser_policy)}

    def fun(spark):
        df = spark.createDataFrame([(invalid,)], "a string")
        return df.selectExpr(sql).collect()

    assert_gpu_and_cpu_error(fun, conf=copy_and_update(parser_policy_dic, ansi_enabled_conf), error_message="Exception")


@pytest.mark.parametrize('parser_policy', ["CORRECTED", "EXCEPTION"], ids=idfn)
# first get expected string via `date_format`
def test_string_to_timestamp_functions_ansi_valid(parser_policy):
    expr_format = "{operator}(date_format(a, '{fmt}'), '{fmt}')"
    formats = ['yyyy-MM-dd', 'yyyy/MM/dd', 'yyyy-MM', 'yyyy/MM', 'dd/MM/yyyy', 'yyyy-MM-dd HH:mm:ss',
               'MM-dd', 'MM/dd', 'dd-MM', 'dd/MM', 'MM/yyyy', 'MM-yyyy', 'MM/dd/yyyy', 'MM-dd-yyyy']
    operators = ["to_unix_timestamp", "unix_timestamp", "to_timestamp", "to_date"]
    format_operator_pairs = [(fmt, operator) for fmt in formats for operator in operators]
    expr_list = [expr_format.format(operator=operator, fmt=fmt) for (fmt, operator) in format_operator_pairs]
    parser_policy_dic = {"spark.sql.legacy.timeParserPolicy": "{}".format(parser_policy)}

    def fun(spark):
        df = spark.createDataFrame([(datetime(1970, 8, 12, tzinfo=timezone.utc),)], "a timestamp")
        return df.selectExpr(expr_list)

    assert_gpu_and_cpu_are_equal_collect(fun, conf=copy_and_update(parser_policy_dic, ansi_enabled_conf))


@disable_ansi_mode
def test_string_to_timestamp_functions_corrected_yyyyMMdd():
    data = [
        ("20260625",),  # valid
        ("20240229",),  # valid leap day
        ("99991231",),  # valid upper four-digit year boundary
        ("20260625x",),  # trailing character
        ("2024101",),  # too few digits
        ("202606250",),  # too many digits
        ("20260230",),  # invalid day
        ("20261301",),  # invalid month
        ("20260001",),  # zero month
        ("2026a625",),  # non-digit
        (" 20260625",),  # leading whitespace
        ("20260625 ",),  # trailing whitespace
    ]
    operators = ["to_unix_timestamp", "unix_timestamp", "to_timestamp", "to_date"]
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.createDataFrame(data, "a string").selectExpr(*[
            "{}(a, 'yyyyMMdd')".format(operator) for operator in operators
        ]),
        {'spark.sql.legacy.timeParserPolicy': 'CORRECTED',
         'spark.rapids.sql.incompatibleDateFormats.enabled': False})


@pytest.mark.parametrize('operator',
                         ["to_unix_timestamp", "unix_timestamp", "to_timestamp", "to_date"],
                         ids=idfn)
def test_string_to_timestamp_functions_corrected_yyyyMMdd_ansi_valid(operator):
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.createDataFrame([("20260625",)], "a string")
            .selectExpr("{}(a, 'yyyyMMdd')".format(operator)),
        {'spark.sql.ansi.enabled': True,
         'spark.sql.legacy.timeParserPolicy': 'CORRECTED',
         'spark.rapids.sql.incompatibleDateFormats.enabled': False})


@pytest.mark.parametrize('operator',
                         ["to_unix_timestamp", "unix_timestamp", "to_timestamp", "to_date"],
                         ids=idfn)
def test_string_to_timestamp_functions_corrected_yyyyMMdd_ansi_invalid(operator):
    assert_gpu_and_cpu_error(
        lambda spark: spark.createDataFrame([("20260230",)], "a string")
            .selectExpr("{}(a, 'yyyyMMdd')".format(operator))
            .collect(),
        conf={
            'spark.sql.ansi.enabled': True,
            'spark.sql.legacy.timeParserPolicy': 'CORRECTED',
            'spark.rapids.sql.incompatibleDateFormats.enabled': False,
        },
        error_message="Exception")


_yyyyMMdd_signed_year_conf = {
    'spark.sql.legacy.timeParserPolicy': 'CORRECTED',
    'spark.sql.session.timeZone': 'UTC',
    'spark.rapids.sql.incompatibleDateFormats.enabled': False,
}


@pytest.mark.parametrize('ansi_enabled', [True, False], ids=['ANSI_ON', 'ANSI_OFF'])
def test_string_to_timestamp_corrected_yyyyMMdd_signed_years(ansi_enabled):
    # Spark's formatter accepts signed and extended years for yyyy. Return epoch seconds so
    # Python's datetime year limit is irrelevant.
    valid = ["+123450101", "-00010101", "+0020240101", "-20240101", "20240501", None]
    invalid = ["123450101", "+20240101"]
    data = [(v,) for v in (valid if ansi_enabled else valid + invalid)]
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.createDataFrame(data, "a string").selectExpr(
            "a",
            "unix_timestamp(a, 'yyyyMMdd')",
            "to_unix_timestamp(a, 'yyyyMMdd')",
            "CAST(to_timestamp(a, 'yyyyMMdd') AS LONG)"),
        copy_and_update(_yyyyMMdd_signed_year_conf, {'spark.sql.ansi.enabled': ansi_enabled}))


@pytest.mark.parametrize('ansi_enabled', [True, False], ids=['ANSI_ON', 'ANSI_OFF'])
def test_string_to_timestamp_corrected_yyyyMMdd_overflow(ansi_enabled):
    # Spark propagates arithmetic overflow even when ANSI is disabled.
    assert_gpu_and_cpu_error(
        lambda spark: spark.createDataFrame([("+9999999990101",)], "a string")
            .selectExpr("to_timestamp(a, 'yyyyMMdd')").collect(),
        conf=copy_and_update(_yyyyMMdd_signed_year_conf,
                             {'spark.sql.ansi.enabled': ansi_enabled}),
        error_message=re.compile('ArithmeticException: long overflow'))


@disable_ansi_mode
@pytest.mark.parametrize('conditional', ['if', 'case'])
def test_string_to_timestamp_corrected_yyyyMMdd_overflow_conditional(conditional):
    # Spark parses only the selected rows, so the overflowing value must not fail the query.
    values = [(0, False, "+9999999990101"), (1, True, "20240501"), (2, None, "+9999999990101")]
    parsed = "to_timestamp(a, 'yyyyMMdd')"
    expression = ('if(ok, {}, cast(null as timestamp))'.format(parsed)
                  if conditional == 'if' else
                  'case when ok then {} else cast(null as timestamp) end'.format(parsed))
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.createDataFrame(values, 'id int, ok boolean, a string')
            .selectExpr('id', expression),
        _yyyyMMdd_signed_year_conf)


@pytest.mark.skipif(is_before_spark_340(), reason='try_to_timestamp SQL is available in Spark 3.4+')
def test_try_to_timestamp_invalid_input_with_ansi(spark_tmp_path):
    data_path = spark_tmp_path + '/TRY_TO_TS_REPRO'

    def fun(spark):
        spark.createDataFrame(
            [(0, 'invalid'), (1, ''), (2, '2024/05/06'), (3, '2024-05-06'), (4, None)],
            'rid long, s string') \
            .coalesce(1).write.mode('overwrite').parquet(data_path)
        return spark.read.parquet(data_path).selectExpr(
            'rid', "try_to_timestamp(s, 'yyyy-MM-dd') AS parsed").orderBy('rid')

    assert_gpu_and_cpu_are_equal_collect(
        fun,
        conf={
            'spark.sql.ansi.enabled': True,
            'spark.sql.session.timeZone': 'UTC'
        })


exception_policy_operators = [
    "to_unix_timestamp", "unix_timestamp", "to_timestamp", "to_date"]
if not is_before_spark_340():
    exception_policy_operators.append("try_to_timestamp")


exception_policy_disagreement_cases = [
    ("2024-05-06xxx", "yyyy-MM-dd"),
    ("2024-1-1", "yyyy-MM-dd"),
    ("2024/1/1", "yyyy/MM/dd"),
    ("2024-1", "yyyy-MM"),
    ("2024/1", "yyyy/MM"),
    ("1/1/2024", "dd/MM/yyyy"),
    ("2024-1-1 1:2:3", "yyyy-MM-dd HH:mm:ss"),
    ("1-1", "MM-dd"),
    ("1/1", "MM/dd"),
    ("1-1", "dd-MM"),
    ("1/1", "dd/MM"),
    ("1/2024", "MM/yyyy"),
    ("1-2024", "MM-yyyy"),
    ("1/1/2024", "MM/dd/yyyy"),
    ("1-1-2024", "MM-dd-yyyy"),
    ("12024", "MMyyyy"),
]

# Spark's LEGACY SimpleDateFormat accepts any Unicode decimal digit, while CORRECTED accepts
# only ASCII digits, so EXCEPTION raises for these values. Each format uses a non-ASCII digit
# script: Arabic-Indic, Extended Arabic-Indic, fullwidth, Devanagari, Bengali or Thai.
unicode_digit_disagreement_cases = [
    ("\u0662\u0660\u0662\u0664-05-06", "yyyy-MM-dd"),
    ("2024/\u0660\u0665/06", "yyyy/MM/dd"),
    ("2024-\u06f0\u06f5", "yyyy-MM"),
    ("\uff12\uff10\uff12\uff14/05", "yyyy/MM"),
    ("06/05/\u0968\u0966\u0968\u096a", "dd/MM/yyyy"),
    ("2024-05-06 1\u0662:00:00", "yyyy-MM-dd HH:mm:ss"),
    ("05-\u0966\u096c", "MM-dd"),
    ("\u0660\u0665/06", "MM/dd"),
    ("06-\uff10\uff15", "dd-MM"),
    ("\u09e6\u09ec/05", "dd/MM"),
    ("05/\u0e52\u0e50\u0e52\u0e54", "MM/yyyy"),
    ("\u0660\u0665-2024", "MM-yyyy"),
    ("05/06/2\u06f0\u06f2\u06f4", "MM/dd/yyyy"),
    ("05-\u0966\u096c-2024", "MM-dd-yyyy"),
    ("\uff10\uff15\u0662\u0660\u0662\u0664", "MMyyyy"),
]

# LEGACY accepts non-ASCII trailing text, so EXCEPTION raises for these values. The GPU leaves
# rows with non-ASCII characters to Spark's LEGACY formatter.
non_ascii_trailing_text_disagreement_cases = [
    ("2024-05-06\u00e9", "yyyy-MM-dd"),
    ("05/06/2024\U0001F600", "MM/dd/yyyy"),
]


@pytest.mark.parametrize('ansi_enabled', [True, False], ids=['ANSI_ON', 'ANSI_OFF'])
@pytest.mark.parametrize('operator', exception_policy_operators, ids=idfn)
@pytest.mark.parametrize('value,fmt',
                         exception_policy_disagreement_cases + unicode_digit_disagreement_cases +
                         non_ascii_trailing_text_disagreement_cases,
                         ids=idfn)
def test_string_to_timestamp_functions_exception_policy_disagreement(
        ansi_enabled, operator, value, fmt):
    def fun(spark):
        return spark.createDataFrame([(value,)], "a string") \
            .selectExpr("{}(a, '{}')".format(operator, fmt)) \
            .collect()

    assert_gpu_and_cpu_error(
        fun,
        conf={
            'spark.sql.ansi.enabled': ansi_enabled,
            'spark.sql.legacy.timeParserPolicy': 'EXCEPTION',
            'spark.rapids.sql.incompatibleDateFormats.enabled': False,
        },
        error_message="different result")


@disable_ansi_mode
@pytest.mark.parametrize('fmt', ['yyyy-MM-dd', 'MMyyyy'], ids=idfn)
def test_string_to_timestamp_exception_policy_non_ascii_without_disagreement(fmt):
    # LEGACY also rejects these non-ASCII values, so EXCEPTION returns null without raising.
    data = [
        ("2024-05-06",),
        ("20240506",),
        ("2024-13-01",),
        ("\u0662\u0660\u0662\u0664-\u0661\u0663-01",),
        ("2024-05-\u0660",),
        ("2024\u5e7405\u670806\u65e5",),
        ("\u65e5\u4ed8",),
        ("2024\u0661\u0663\u0660\u0661",),
        ("\uff12\uff10\uff12\uff14",),
        ("\u00e920240506",),
        (None,),
    ]
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.createDataFrame(data, "a string")
            .selectExpr("a", "to_timestamp(a, '{}')".format(fmt)),
        {'spark.sql.legacy.timeParserPolicy': 'EXCEPTION',
         'spark.rapids.sql.incompatibleDateFormats.enabled': False})


# Spark's LEGACY parser reads a trailing non-ASCII digit as part of the last field, which puts the
# field out of range. EXCEPTION therefore returns null, or a parse error with ANSI, rather than
# reporting a parser disagreement.
non_ascii_legacy_rejected_cases = [
    ("2024-05-3\uff19", "yyyy-MM-dd"),
    ("2024-05-31\uff19", "yyyy-MM-dd"),
    ("2024-05-06 12:00:6\u0669", "yyyy-MM-dd HH:mm:ss"),
    ("05-3\u0669", "MM-dd"),
    ("31/1\u0669", "dd/MM"),
]

# Any error except Spark's upgrade error, whose message says "different result".
_not_upgrade_error = re.compile(r'^(?![\s\S]*different result)[\s\S]*Exception')


@disable_ansi_mode
@pytest.mark.parametrize('value,fmt', non_ascii_legacy_rejected_cases, ids=idfn)
def test_string_to_timestamp_exception_policy_non_ascii_legacy_rejected(value, fmt):
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.createDataFrame([(value,)], "a string").selectExpr(
            "a", *["{}(a, '{}')".format(operator, fmt)
                   for operator in exception_policy_operators]),
        {'spark.sql.legacy.timeParserPolicy': 'EXCEPTION',
         'spark.rapids.sql.incompatibleDateFormats.enabled': False})


@pytest.mark.parametrize('value,fmt', non_ascii_legacy_rejected_cases, ids=idfn)
def test_string_to_timestamp_exception_policy_non_ascii_legacy_rejected_ansi(value, fmt):
    assert_gpu_and_cpu_error(
        lambda spark: spark.createDataFrame([(value,)], "a string")
            .selectExpr("to_timestamp(a, '{}')".format(fmt)).collect(),
        conf={'spark.sql.ansi.enabled': True,
              'spark.sql.legacy.timeParserPolicy': 'EXCEPTION',
              'spark.rapids.sql.incompatibleDateFormats.enabled': False},
        error_message=_not_upgrade_error)


@disable_ansi_mode
def test_string_to_timestamp_exception_policy_non_ascii_rejected_before_disagreement():
    # LEGACY rejects the non-ASCII value, so Spark reports the later ASCII disagreement.
    data = [("2024-05-3\uff19",), ("2024-05-06xxx",)]
    assert_gpu_and_cpu_error(
        lambda spark: spark.createDataFrame(data, "a string").coalesce(1)
            .selectExpr("to_timestamp(a, 'yyyy-MM-dd')")
            .collect(),
        conf={'spark.sql.legacy.timeParserPolicy': 'EXCEPTION',
              'spark.rapids.sql.incompatibleDateFormats.enabled': False},
        error_message="2024-05-06xxx")


@pytest.mark.parametrize('ansi_enabled', [True, False], ids=['ANSI_ON', 'ANSI_OFF'])
@pytest.mark.parametrize('conditional', ['if', 'case'])
@pytest.mark.parametrize('value,valid,fmt', [
    ("12024", "052024", "MMyyyy"),
    ("2024-05-06xxx", "2024-05-06", "yyyy-MM-dd"),
    ("\u0662\u0660\u0662\u0664-05-06", "2024-05-06", "yyyy-MM-dd"),
], ids=idfn)
def test_string_to_timestamp_exception_policy_conditional(ansi_enabled, conditional, value,
                                                          valid, fmt):
    # Spark parses only the selected rows, so an unselected disagreement must not fail the query.
    values = [(0, False, value), (1, True, valid), (2, None, value)]
    parsed = "to_timestamp(a, '{}')".format(fmt)
    expression = ('if(ok, {}, cast(null as timestamp))'.format(parsed)
                  if conditional == 'if' else
                  'case when ok then {} else cast(null as timestamp) end'.format(parsed))
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.createDataFrame(values, 'id int, ok boolean, a string')
            .selectExpr('id', expression),
        {'spark.sql.ansi.enabled': ansi_enabled,
         'spark.sql.legacy.timeParserPolicy': 'EXCEPTION',
         'spark.rapids.sql.incompatibleDateFormats.enabled': False})


@disable_ansi_mode
def test_string_to_timestamp_exception_policy_first_disagreement_is_non_ascii():
    # The non-ASCII disagreement precedes an ASCII one, so Spark reports the non-ASCII value.
    unicode_value = "2024-05-\u0660\u0666"
    data = [("2024-05-06",), (unicode_value,), ("2024-1-1",)]
    assert_gpu_and_cpu_error(
        lambda spark: spark.createDataFrame(data, "a string").coalesce(1)
            .selectExpr("to_timestamp(a, 'yyyy-MM-dd')")
            .collect(),
        conf={'spark.sql.legacy.timeParserPolicy': 'EXCEPTION',
              'spark.rapids.sql.incompatibleDateFormats.enabled': False},
        error_message=unicode_value)


# Invalid UTF-8 without continuation bytes, such as a stray Latin-1 byte, decodes to U+FFFD on the
# CPU, which LEGACY reads as a non-digit with JDK 9+ default locale data (#16433 covers JDK 8).
# Such a row has as many bytes as characters, so the GPU decides it without the host check.
stray_utf8_lead_byte_disagreement_cases = [
    (b"2024-05-06\xc3", "yyyy-MM-dd"),
    (b"2024-05-06 Montr\xe9al", "yyyy-MM-dd"),
    (b"05/06/2024\xff", "MM/dd/yyyy"),
    (b"012024\xc3", "MMyyyy"),
]


@pytest.mark.parametrize('ansi_enabled', [True, False], ids=['ANSI_ON', 'ANSI_OFF'])
@pytest.mark.parametrize('operator', exception_policy_operators, ids=idfn)
@pytest.mark.parametrize('value,fmt', stray_utf8_lead_byte_disagreement_cases, ids=idfn)
def test_string_to_timestamp_exception_policy_stray_utf8_lead_byte(
        ansi_enabled, operator, value, fmt):
    def fun(spark):
        return spark.createDataFrame([(bytearray(value),)], "b binary") \
            .selectExpr("{}(cast(b as string), '{}')".format(operator, fmt)) \
            .collect()

    assert_gpu_and_cpu_error(
        fun,
        conf={
            'spark.sql.ansi.enabled': ansi_enabled,
            'spark.sql.legacy.timeParserPolicy': 'EXCEPTION',
            'spark.rapids.sql.incompatibleDateFormats.enabled': False,
        },
        error_message="different result")


@disable_ansi_mode
def test_string_to_timestamp_exception_policy_stray_utf8_lead_byte_without_disagreement():
    # LEGACY reads day 0 from "0" followed by U+FFFD, so neither parser accepts the first value.
    data = [(bytearray(b"2024-05-0\xc3"),), (bytearray(b"2024-05-06"),), (None,)]
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.createDataFrame(data, "b binary")
            .selectExpr("to_timestamp(cast(b as string), 'yyyy-MM-dd')"),
        {'spark.sql.legacy.timeParserPolicy': 'EXCEPTION',
         'spark.rapids.sql.incompatibleDateFormats.enabled': False})


@disable_ansi_mode
def test_string_to_timestamp_corrected_policy_unicode_digits():
    cases = unicode_digit_disagreement_cases + [("202405\u0660\u0666", "yyyyMMdd")]
    data = [(value,) for (value, _) in cases]
    formats = [fmt for (_, fmt) in cases]
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.createDataFrame(data, "a string").selectExpr(
            "a", *["to_timestamp(a, '{}')".format(fmt) for fmt in formats]),
        {'spark.sql.legacy.timeParserPolicy': 'CORRECTED',
         'spark.rapids.sql.incompatibleDateFormats.enabled': False})


# https://github.com/NVIDIA/cudf-spark/issues/16718
@disable_ansi_mode  # ANSI mode is tested by test_string_to_timestamp_functions_ansi_invalid.
@tz_sensitive_test
@pytest.mark.parametrize('operator', exception_policy_operators, ids=idfn)
def test_string_to_timestamp_corrected_slash_date_requires_two_digits(operator):
    data = [("2024/05/06",), ("2024/5/6",), ("2024/5/06",), ("2024/05/6",)]
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.createDataFrame(data, "a string")
            .selectExpr("a", "{}(a, 'yyyy/MM/dd')".format(operator)),
        {'spark.sql.legacy.timeParserPolicy': 'CORRECTED',
         'spark.rapids.sql.incompatibleDateFormats.enabled': False})


@pytest.mark.parametrize('ansi_enabled', [True, False], ids=['ANSI_ON', 'ANSI_OFF'])
@pytest.mark.parametrize('data_gen', date_n_time_gens, ids=idfn)
@tz_sensitive_test
def test_unix_timestamp_runtime_fallback(data_gen, ansi_enabled):
    # We will do a CPU fallback during runtime for timezones with transitions during 
    # years > 2200 as described in https://github.com/NVIDIA/spark-rapids/issues/6840
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark : unary_op_df(spark, data_gen).select(f.unix_timestamp(f.col("a"))),
        {'spark.sql.ansi.enabled': ansi_enabled})

@pytest.mark.parametrize('ansi_enabled', [True, False], ids=['ANSI_ON', 'ANSI_OFF'])
@pytest.mark.parametrize('data_gen', tz_rules_date_n_time_gens, ids=idfn)
@tz_sensitive_test
def test_unix_timestamp_tz_rules(data_gen, ansi_enabled):
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark : unary_op_df(spark, data_gen).select(f.unix_timestamp(f.col("a"))),
        {'spark.sql.ansi.enabled': ansi_enabled})


str_date_and_format_gen_all = [pytest.param(StringGen('[0-9]{4}/[01][0-9]'),'yyyy/MM', marks=pytest.mark.xfail(reason="cudf does no checks")),
        (StringGen('[0-9]{4}/[01][12]/[0-2][1-8]'),'yyyy/MM/dd'),
        (StringGen('[01][12]/[0-2][1-8]'), 'MM/dd'),
        (StringGen('[0-2][1-8]/[01][12]'), 'dd/MM'),
        (ConvertGen(DateGen(nullable=False), lambda d: d.strftime('%Y/%m').zfill(7), data_type=StringType()), 'yyyy/MM')]

str_date_and_format_gen_tz_max = [pytest.param(StringGen('[0-9]{4}/[01][0-9]'),'yyyy/MM', marks=pytest.mark.xfail(reason="cudf does no checks")),
        (StringGen('1[0-9]{3}/[01][12]/[0-2][1-8]'),'yyyy/MM/dd'),
        (StringGen('2[0-1][0-9]{2}/[01][12]/[0-2][1-8]'),'yyyy/MM/dd'),
        (StringGen('[01][12]/[0-2][1-8]'), 'MM/dd'),
        (StringGen('[0-2][1-8]/[01][12]'), 'dd/MM'),
        (ConvertGen(DateGen(nullable=False), lambda d: d.strftime('%Y/%m').zfill(7), data_type=StringType()), 'yyyy/MM')]

# get invalid date string df
def invalid_date_string_df(spark):
    return spark.createDataFrame([['invalid_date_string']], "a string")

@pytest.mark.parametrize('ansi_enabled', [True, False], ids=['ANSI_ON', 'ANSI_OFF'])
@pytest.mark.parametrize('data_gen,date_form', str_date_and_format_gen_tz_max, ids=idfn)
def test_string_to_unix_timestamp_tz_rules(data_gen, date_form, ansi_enabled):
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark : unary_op_df(spark, data_gen, seed=1).selectExpr("to_unix_timestamp(a, '{}')".format(date_form)),
        {'spark.sql.ansi.enabled': ansi_enabled})

@pytest.mark.parametrize('ansi_enabled', [True, False], ids=['ANSI_ON', 'ANSI_OFF'])
@pytest.mark.parametrize('data_gen,date_form', str_date_and_format_gen_all, ids=idfn)
def test_string_to_unix_timestamp_runtime_fallback(data_gen, date_form, ansi_enabled):
    # We will do a CPU fallback during runtime for timezones with transitions during 
    # years > 2200 as described in https://github.com/NVIDIA/spark-rapids/issues/6840
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark : unary_op_df(spark, data_gen, seed=1).selectExpr("to_unix_timestamp(a, '{}')".format(date_form)),
        {'spark.sql.ansi.enabled': ansi_enabled})

def test_string_to_unix_timestamp_ansi_exception():
    assert_gpu_and_cpu_error(
        lambda spark : invalid_date_string_df(spark).selectExpr("to_unix_timestamp(a, '{}')".format('yyyy/MM/dd')).collect(),
        error_message="Exception",
        conf=ansi_enabled_conf)

@pytest.mark.parametrize('ansi_enabled', [True, False], ids=['ANSI_ON', 'ANSI_OFF'])
@pytest.mark.parametrize('data_gen,date_form', str_date_and_format_gen_tz_max, ids=idfn)
def test_string_unix_timestamp_tz_rules(data_gen, date_form, ansi_enabled):
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark : unary_op_df(spark, data_gen, seed=1).select(f.unix_timestamp(f.col('a'), date_form)),
        {'spark.sql.ansi.enabled': ansi_enabled})

@pytest.mark.parametrize('ansi_enabled', [True, False], ids=['ANSI_ON', 'ANSI_OFF'])
@pytest.mark.parametrize('data_gen,date_form', str_date_and_format_gen_all, ids=idfn)
def test_string_unix_timestamp_runtime_fallback(data_gen, date_form, ansi_enabled):
    # We will do a CPU fallback during runtime for timezones with transitions during 
    # years > 2200 as described in https://github.com/NVIDIA/spark-rapids/issues/6840
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark : unary_op_df(spark, data_gen, seed=1).select(f.unix_timestamp(f.col('a'), date_form)),
        {'spark.sql.ansi.enabled': ansi_enabled})

def test_string_unix_timestamp_ansi_exception():
    assert_gpu_and_cpu_error(
        lambda spark : invalid_date_string_df(spark).select(f.unix_timestamp(f.col('a'), 'yyyy/MM/dd')).collect(),
        error_message="Exception",
        conf=ansi_enabled_conf)


@disable_ansi_mode  # ANSI mode is tested separately.
@tz_sensitive_test
@pytest.mark.parametrize('parser_policy', ["CORRECTED", "EXCEPTION"], ids=idfn)
def test_to_timestamp_runtime_fallback(parser_policy):
    # We will do a CPU fallback during runtime for timezones with transitions during 
    # years > 2200 as described in https://github.com/NVIDIA/spark-rapids/issues/6840
    gen = StringGen("[0-9]{3}[1-9]-(0[1-9]|1[0-2])-(0[1-9]|[1-2][0-9]) ([0-1][0-9]|2[0-3]):[0-5][0-9]:[0-5][0-9]")
    if get_test_tz() == "Asia/Shanghai":
        # ensure some times around transition are tested
        gen = gen.with_special_case("1991-04-14 02:00:00")\
        .with_special_case("1991-04-14 02:30:00")\
        .with_special_case("1991-04-14 03:00:00")\
        .with_special_case("1991-09-15 02:00:00")\
        .with_special_case("1991-09-15 02:30:00")\
        .with_special_case("1991-09-15 03:00:00")
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark : unary_op_df(spark, gen)
            .select(f.col("a"), f.to_timestamp(f.col("a"), "yyyy-MM-dd HH:mm:ss")),
        { "spark.sql.legacy.timeParserPolicy": parser_policy})

@disable_ansi_mode  # ANSI mode is tested separately.
@tz_sensitive_test
@pytest.mark.parametrize('parser_policy', ["CORRECTED", "EXCEPTION"], ids=idfn)
def test_to_timestamp_tz_rules(parser_policy):
    gen = StringGen("(19[0-9]{2}|20[0-9]{2}|21[0-9]{2})-(0[1-9]|1[0-2])-(0[1-9]|[1-2][0-9]|3[0-1]) ([0-1][0-9]|2[0-3]):[0-5][0-9]:[0-5][0-9]")
    if get_test_tz() == "Asia/Shanghai":
        # ensure some times around transition are tested
        gen = gen.with_special_case("1991-04-14 02:00:00")\
        .with_special_case("1991-04-14 02:30:00")\
        .with_special_case("1991-04-14 03:00:00")\
        .with_special_case("1991-09-15 02:00:00")\
        .with_special_case("1991-09-15 02:30:00")\
        .with_special_case("1991-09-15 03:00:00")
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark : unary_op_df(spark, gen)
            .select(f.col("a"), f.to_timestamp(f.col("a"), "yyyy-MM-dd HH:mm:ss")),
        { "spark.sql.legacy.timeParserPolicy": parser_policy})

legacy_formats_for_legacy_mode = [
    pytest.param('yyyyMMdd', 'yyyyMMdd', id='yyyyMMdd'),
    pytest.param('yyyymmdd', 'yyyymmdd', id='yyyymmdd'),
    pytest.param('yyyy-mm-dd', 'yyyy-mm-dd', id='yyyy-mm-dd'),
    pytest.param('yyyyMMdd', 'yyyy-MM-dd HH:mm:ss.SSS', id='yyyyMMdd-to-millis')
]

# mm: minute; MM: month
@disable_ansi_mode
@pytest.mark.parametrize("input_format, output_format", legacy_formats_for_legacy_mode)
# Test years after 1900, refer to issues: https://github.com/NVIDIA/spark-rapids/issues/11543, https://github.com/NVIDIA/spark-rapids/issues/11539
@pytest.mark.skipif(get_test_tz() != "Asia/Shanghai" and get_test_tz() != "UTC", reason="https://github.com/NVIDIA/spark-rapids/issues/11562")
def test_formats_for_legacy_mode(input_format, output_format):
    gen = StringGen('(19[0-9]{2}|[2-9][0-9]{3})([0-9]{4})')
    assert_gpu_and_cpu_are_equal_sql(
        lambda spark : unary_op_df(spark, gen),
        "tab",
        '''select unix_timestamp(a, '{input_format}'),
                  from_unixtime(unix_timestamp(a, '{input_format}'), '{output_format}'),
                  date_format(to_timestamp(a, '{input_format}'), '{output_format}')
           from tab
        '''.format(input_format=input_format, output_format=output_format),
        {'spark.sql.legacy.timeParserPolicy': 'LEGACY',
         'spark.rapids.sql.incompatibleDateFormats.enabled': True})


@disable_ansi_mode
def test_date_format_timestamp_millis_legacy_prc():
    seconds_gen = LongGen(
        min_val=0,
        max_val=int(last_supported_tz_time.timestamp()),
        nullable=False,
        special_cases=[])
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: unary_op_df(spark, seconds_gen).selectExpr(*[
            "date_format(timestamp_millis(a * 1000 + {}), "
            "'yyyy-MM-dd HH:mm:ss.SSS')".format(offset)
            for offset in [1, 123, 999]
        ]),
        {'spark.sql.legacy.timeParserPolicy': 'LEGACY',
         'spark.rapids.sql.incompatibleDateFormats.enabled': True,
         'spark.sql.session.timeZone': 'PRC'})


# mm: minute; MM: month
@disable_ansi_mode
@pytest.mark.skipif(get_test_tz() != "Asia/Shanghai" and get_test_tz() != "UTC", reason="https://github.com/NVIDIA/spark-rapids/issues/11562")
def test_formats_for_legacy_mode_other_formats_runtime_fallback():
    # We will do a CPU fallback during runtime for timezones with transitions during 
    # years > 2200 as described in https://github.com/NVIDIA/spark-rapids/issues/6840
    format = "yyyyMMdd HH:mm:ss"
    # Test years after 1900,
    gen = StringGen('(19[0-9]{2}|[2-9][0-9]{3})([0-9]{4}) [0-9]{2}:[0-9]{2}:[0-9]{2}')
    assert_gpu_and_cpu_are_equal_sql(
        lambda spark : unary_op_df(spark, gen),
        "tab",
        '''select unix_timestamp(a, '{}'),
                  from_unixtime(unix_timestamp(a, '{}'), '{}'),
                  date_format(to_timestamp(a, '{}'), '{}')
           from tab
        '''.format(format, format, format, format, format),
        {'spark.sql.legacy.timeParserPolicy': 'LEGACY',
         'spark.rapids.sql.incompatibleDateFormats.enabled': True})

# mm: minute; MM: month
@disable_ansi_mode
@pytest.mark.skipif(get_test_tz() != "Asia/Shanghai" and get_test_tz() != "UTC", reason="https://github.com/NVIDIA/spark-rapids/issues/11562")
def test_formats_for_legacy_mode_other_formats_tz_rules():
    format = "yyyyMMdd HH:mm:ss"
    # Test years after 1900, before 2200 see https://github.com/NVIDIA/spark-rapids/issues/6840
    gen = StringGen('(19[0-9]{2}|2[0-1][0-9]{2})([0-9]{4}) [0-9]{2}:[0-9]{2}:[0-9]{2}')
    assert_gpu_and_cpu_are_equal_sql(
        lambda spark : unary_op_df(spark, gen),
        "tab",
        '''select unix_timestamp(a, '{}'),
                  from_unixtime(unix_timestamp(a, '{}'), '{}'),
                  date_format(to_timestamp(a, '{}'), '{}')
           from tab
        '''.format(format, format, format, format, format),
        {'spark.sql.legacy.timeParserPolicy': 'LEGACY',
         'spark.rapids.sql.incompatibleDateFormats.enabled': True})

@disable_ansi_mode
@allow_non_gpu('ProjectExec', 'GetTimestamp')
def test_to_timestamp_legacy_millisecond_format_fallback():
    conf = {
        'spark.sql.legacy.timeParserPolicy': 'LEGACY',
        'spark.rapids.sql.incompatibleDateFormats.enabled': True,
        'spark.rapids.sql.expression.cpuBridge.enabled': False
    }
    assert_gpu_fallback_collect(
        lambda spark: spark.createDataFrame(
            [('2024-01-01 00:00:00.123',)], 'a string')
            .selectExpr("to_timestamp(a, 'yyyy-MM-dd HH:mm:ss.SSS')"),
        'GetTimestamp',
        conf)


# SimpleDateFormat uses the pattern width only for a field followed by another numeric field.
# Other fields, including years, accept variable-width digits.
@disable_ansi_mode
@pytest.mark.parametrize('fmt,values', [
    ('yyyyMMdd', ["20240506", "2024101", "202410001", "2024050", "202411", "202405061",
                  " 20240506", "20240506 ", "00000101"]),
    ('yyyy-MM-dd', ["2024-5-6", "02024-05-06", "12024-05-06", "0000-01-01", "2024-05-06x",
                    " 2024-05-06", "2024- 5- 6"]),
    ('yyyy-mm-dd', ["2024-5-6", "2024-05-06", "12024-5-6"]),
], ids=idfn)
def test_to_timestamp_legacy_variable_width_fields(fmt, values):
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.createDataFrame([(v,) for v in values], "a string")
            .selectExpr("a", "unix_timestamp(a, '{}')".format(fmt)),
        {'spark.sql.legacy.timeParserPolicy': 'LEGACY',
         'spark.rapids.sql.incompatibleDateFormats.enabled': True})


@disable_ansi_mode
@tz_sensitive_test
@pytest.mark.parametrize("input_str", [
    "1999-12-31 11:59:59",
    "1999-12-31  11:59:59",
    "1999-12-31   11:59:59",
    "1999-12-31 \t 11:59:59",
    "1999-12-31 11: 59: 59",
], ids=idfn)
def test_to_timestamp_legacy_multi_whitespace(input_str):
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.createDataFrame([(input_str,)], "a string")
            .select(f.to_timestamp(f.col("a"), "yyyy-MM-dd HH:mm:ss")),
        {'spark.sql.legacy.timeParserPolicy': 'LEGACY',
         'spark.rapids.sql.incompatibleDateFormats.enabled': True})

# LEGACY SimpleDateFormat skips only space and tab before fields, so a leading space/tab parses but
# any other leading control byte (\r \f \v \b ...) is NULL on CPU. The GPU outer trim must match
# and not strip arbitrary control characters.
@disable_ansi_mode
@tz_sensitive_test
@pytest.mark.parametrize("input_str", [
    " 2024-05-06",
    "\t2024-05-06",
    "\r2024-05-06",
    "\f2024-05-06",
    "\v2024-05-06",
    "\b2024-05-06",
], ids=idfn)
def test_to_timestamp_legacy_leading_control_chars(input_str):
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.createDataFrame([(input_str,)], "a string")
            .select(f.to_timestamp(f.col("a"), "yyyy-MM-dd")),
        {'spark.sql.legacy.timeParserPolicy': 'LEGACY',
         'spark.rapids.sql.incompatibleDateFormats.enabled': True})

@disable_ansi_mode
@tz_sensitive_test
@pytest.mark.parametrize("parser_policy", ['LEGACY', 'CORRECTED'], ids=idfn)
def test_to_timestamp_rejects_t_separator(parser_policy):
    conf = {'spark.sql.legacy.timeParserPolicy': parser_policy}
    if parser_policy == 'LEGACY':
        conf['spark.rapids.sql.incompatibleDateFormats.enabled'] = True
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.createDataFrame(
            [("1999-12-31 11:59:59",), ("1999-12-31T11:59:59",)], "a string")
            .select(f.to_timestamp(f.col("a"), "yyyy-MM-dd HH:mm:ss")),
        conf)

@disable_ansi_mode
@tz_sensitive_test
def test_to_timestamp_legacy_packed_rejects_t_separator():
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.createDataFrame(
            [("20241231 23:59:58",), ("20241231T23:59:58",)], "a string")
            .select(f.to_timestamp(f.col("a"), "yyyyMMdd HH:mm:ss")),
        {'spark.sql.legacy.timeParserPolicy': 'LEGACY',
         'spark.rapids.sql.incompatibleDateFormats.enabled': True})

# Spark 4.0+ defaults timeParserPolicy to CORRECTED, while the plugin's getTimeParserPolicy falls
# back to EXCEPTION. Both route through the non-legacy parser, so with the policy left UNSET the
# GPU and CPU must still agree: one ' ' separator only, no leading-whitespace trim ('T', double
# space, leading control char all NULL).
@disable_ansi_mode  # ANSI mode is tested separately.
@tz_sensitive_test
@pytest.mark.skipif(is_before_spark_400(),
                    reason="Spark 4.0+ defaults timeParserPolicy to CORRECTED")
def test_to_timestamp_unset_policy_corrected_default():
    data = [("2024-05-06 11:59:59",), ("2024-05-06  11:59:59",),
            ("2024-05-06T11:59:59",), ("\r2024-05-06 11:59:59",)]
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.createDataFrame(data, "a string")
            .select(f.to_timestamp(f.col("a"), "yyyy-MM-dd HH:mm:ss")))


@disable_ansi_mode  # ANSI mode is tested separately.
@tz_sensitive_test
@pytest.mark.skipif(is_before_spark_400(),
                    reason="Spark 4.0+ defaults timeParserPolicy to CORRECTED")
def test_to_timestamp_yyyyMMdd_unset_policy_corrected_default():
    data = [("20260625",), ("20260625x",), ("2024101",), ("20260230",)]
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.createDataFrame(data, "a string")
            .select(f.to_timestamp(f.col("a"), "yyyyMMdd")))


@disable_ansi_mode
@allow_non_gpu('ProjectExec', 'GetTimestamp')
def test_to_timestamp_yyyyMMdd_exception_policy_fallback():
    # The fused EXCEPTION parser does not support signed or extended years, so yyyyMMdd falls
    # back to the CPU under EXCEPTION.
    conf = {
        'spark.sql.legacy.timeParserPolicy': 'EXCEPTION',
        'spark.rapids.sql.incompatibleDateFormats.enabled': False,
        'spark.rapids.sql.expression.cpuBridge.enabled': False,
    }
    assert_gpu_fallback_collect(
        lambda spark: spark.createDataFrame([("20240101",), ("+0020240101",)], "a string")
            .selectExpr("to_timestamp(a, 'yyyyMMdd')"),
        'GetTimestamp',
        conf)


@tz_sensitive_test
@pytest.mark.parametrize("ansi_enabled", [True, False], ids=['ANSI_ON', 'ANSI_OFF'])
def test_to_date(ansi_enabled):
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark : unary_op_df(spark, date_gen)
            .select(f.to_date(f.col("a").cast('string'), "yyyy-MM-dd")),
        {'spark.sql.ansi.enabled': ansi_enabled})

# invalid values for operators: to_date, to_timestamp; Spark 320 and 320+ do not support special datetime: e.g.: now, today, ...
_invalid_values_for_to_datetime = ['now', 'today', '']

# test ANSI mode, invalid input
@pytest.mark.parametrize('invalid', _invalid_values_for_to_datetime)
def test_to_date_ansi_on_invalid_value(invalid):
    assert_gpu_and_cpu_error(
        lambda spark: spark.createDataFrame([(invalid,)], "a string").select(f.to_date(f.col("a"), "yyyy-MM-dd")).collect(),
        conf = ansi_enabled_conf,
        error_message="Exception")

# test ANSI mode, invalid input
@pytest.mark.parametrize('invalid', _invalid_values_for_to_datetime)
def test_to_timestamp_ansi_on_invalid_value(invalid):
    assert_gpu_and_cpu_error(
        lambda spark: spark.createDataFrame([(invalid,)], "a string").select(f.to_timestamp(f.col("a"), "yyyy-MM-dd")).collect(),
        conf = ansi_enabled_conf,
        error_message="Exception")

@tz_sensitive_test
@pytest.mark.parametrize('data_gen', [StringGen('0[1-9][0-9]{4}')], ids=idfn)
def test_to_date_format_MMyyyy(data_gen):
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: unary_op_df(spark, data_gen).select(f.to_date(f.col("a"), "MMyyyy")),
        {'spark.sql.legacy.timeParserPolicy': 'CORRECTED'})


@disable_ansi_mode
def test_to_date_format_MMyyyy_exception_policy():
    conf = {
        'spark.sql.legacy.timeParserPolicy': 'EXCEPTION',
        'spark.rapids.sql.expression.cpuBridge.enabled': False,
    }
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.createDataFrame([("012024",)], "a string")
            .select(f.to_date(f.col("a"), "MMyyyy")),
        conf)


@disable_ansi_mode
def test_to_date_format_MMyyyy_exception_policy_disagreement():
    assert_gpu_and_cpu_error(
        lambda spark: spark.createDataFrame([("12024",)], "a string")
            .select(f.to_date(f.col("a"), "MMyyyy"))
            .collect(),
        conf={
            'spark.sql.legacy.timeParserPolicy': 'EXCEPTION',
            'spark.rapids.sql.expression.cpuBridge.enabled': False,
        },
        error_message="different result")

def test_to_date_ansi_exception():
    assert_gpu_and_cpu_error(
        lambda spark : invalid_date_string_df(spark).select(f.to_date(f.col("a"), "yyyy-MM-dd")).collect(),
        error_message="Exception",
        conf=ansi_enabled_conf)

supported_date_formats = ['yyyy-MM-dd', 'yyyy-MM', 'yyyy/MM/dd', 'yyyy/MM', 'dd/MM/yyyy',
                          'MM-dd', 'MM/dd', 'dd-MM', 'dd/MM']
@pytest.mark.parametrize('date_format', supported_date_formats, ids=idfn)
@pytest.mark.parametrize('data_gen', [date_gen], ids=idfn)
@allow_non_gpu('DateFormatClass', 'Cast')
def test_date_format_for_date_runtime_fallback(data_gen, date_format):
    # We will do a CPU fallback during runtime for timezones with transitions during 
    # years > 2200 as described in https://github.com/NVIDIA/spark-rapids/issues/6840
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark : unary_op_df(spark, data_gen).selectExpr("date_format(a, '{}')".format(date_format)))
    
@pytest.mark.parametrize('date_format', supported_date_formats, ids=idfn)
@pytest.mark.parametrize('data_gen', [tz_rules_date_gen], ids=idfn)
@allow_non_gpu('ProjectExec')
def test_date_format_for_date_tz_rules(data_gen, date_format):
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark : unary_op_df(spark, data_gen).selectExpr("date_format(a, '{}')".format(date_format)))

@pytest.mark.parametrize('date_format', supported_date_formats, ids=idfn)
# use 9999-12-30 instead of 9999-12-31 to avoid the issue: https://github.com/NVIDIA/spark-rapids/issues/10083
@pytest.mark.parametrize('data_gen', [TimestampGen(end=datetime(9999, 12, 30, 23, 59, 59, 999999, tzinfo=timezone.utc))], ids=idfn)
def test_date_format_for_time_runtime_fallback(data_gen, date_format):
    # We will do a CPU fallback during runtime for timezones with transitions during 
    # years > 2200 as described in https://github.com/NVIDIA/spark-rapids/issues/6840
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark : unary_op_df(spark, data_gen).selectExpr("date_format(a, '{}')".format(date_format)))
    
@pytest.mark.parametrize('date_format', supported_date_formats, ids=idfn)
# use 9999-12-30 instead of 9999-12-31 to avoid the issue: https://github.com/NVIDIA/spark-rapids/issues/10083
@pytest.mark.parametrize('data_gen', [TimestampGen(end=datetime(2200, 12, 30, 23, 59, 59, 999999, tzinfo=timezone.utc))], ids=idfn)
def test_date_format_for_time_tz_rules(data_gen, date_format):
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark : unary_op_df(spark, data_gen).selectExpr("date_format(a, '{}')".format(date_format)))

@pytest.mark.parametrize('date_format', supported_date_formats + ['yyyyMMdd'], ids=idfn)
# from 0001-02-01 to 9999-12-30 to avoid 'year 0 is out of range'
@pytest.mark.parametrize('data_gen', [LongGen(min_val=int(datetime(1, 2, 1).timestamp()), max_val=int(datetime(2200, 12, 30).timestamp()))], ids=idfn)
def test_from_unixtime(data_gen, date_format):
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark : unary_op_df(spark, data_gen, length=5).selectExpr("from_unixtime(a, '{}')".format(date_format)))

@pytest.mark.parametrize('date_format', supported_date_formats + ['yyyyMMdd'], ids=idfn)
# from 0001-02-01 to 9999-12-30 to avoid 'year 0 is out of range'
@pytest.mark.parametrize('data_gen', [LongGen(min_val=int(datetime(1, 2, 1).timestamp()), max_val=int(datetime(9999, 12, 30).timestamp()))], ids=idfn)
def test_from_unixtime_runtime_fallback(data_gen, date_format):
    # We will do a CPU fallback during runtime for timezones with transitions during 
    # years > 2200 as described in https://github.com/NVIDIA/spark-rapids/issues/6840
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark : unary_op_df(spark, data_gen, length=5).selectExpr("from_unixtime(a, '{}')".format(date_format)))

unsupported_date_formats = ['F']
@pytest.mark.parametrize('date_format', unsupported_date_formats, ids=idfn)
@pytest.mark.parametrize('data_gen', date_n_time_gens, ids=idfn)
@allow_non_gpu('DateFormatClass', 'Cast')
def test_date_format_f(data_gen, date_format):
    assert_gpu_fallback_collect(
        lambda spark : unary_op_df(spark, data_gen).selectExpr("date_format(a, '{}')".format(date_format)),
        'DateFormatClass')

@pytest.mark.parametrize('date_format', unsupported_date_formats, ids=idfn)
@pytest.mark.parametrize('data_gen', date_n_time_gens, ids=idfn)
@allow_non_gpu('DateFormatClass', 'Cast')
def test_date_format_f_incompat(data_gen, date_format):
    # note that we can't support it even with incompatibleDateFormats enabled
    conf = {"spark.rapids.sql.incompatibleDateFormats.enabled": "true"}
    assert_gpu_fallback_collect(
        lambda spark : unary_op_df(spark, data_gen).selectExpr("date_format(a, '{}')".format(date_format)),
        'DateFormatClass', conf)

maybe_supported_date_formats = ['dd-MM-yyyy', 'yyyy-MM-dd HH:mm:ss.SSS', 'yyyy-MM-dd HH:mm:ss.SSSSSS']
@pytest.mark.parametrize('date_format', ['dd-MM-yyyy', 'yyyy-MM-dd HH:mm:ss.SSSSSS'], ids=idfn)
@pytest.mark.parametrize('data_gen', date_n_time_gens, ids=idfn)
@allow_non_gpu('DateFormatClass', 'Cast')
def test_date_format_maybe(data_gen, date_format):
    assert_gpu_fallback_collect(
        lambda spark : unary_op_df(spark, data_gen).selectExpr("date_format(a, '{}')".format(date_format)),
        'DateFormatClass')

@pytest.mark.parametrize('date_format', maybe_supported_date_formats, ids=idfn)

@pytest.mark.parametrize('data_gen', [date_gen,
                                      # use 9999-12-30 instead of 9999-12-31 to avoid the issue: https://github.com/NVIDIA/spark-rapids/issues/10083
                                      TimestampGen(end=datetime(9999, 12, 30, 23, 59, 59, 999999, tzinfo=timezone.utc))
                                      ], ids=idfn)
@allow_non_gpu(*non_utc_allow)
def test_date_format_maybe_incompat_runtime_fallback(data_gen, date_format):
    # We will do a CPU fallback during runtime for timezones with transitions during 
    # years > 2200 as described in https://github.com/NVIDIA/spark-rapids/issues/6840
    conf = {"spark.rapids.sql.incompatibleDateFormats.enabled": "true"}
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark : unary_op_df(spark, data_gen).selectExpr("date_format(a, '{}')".format(date_format)), conf)

@pytest.mark.parametrize('date_format', maybe_supported_date_formats, ids=idfn)

@pytest.mark.parametrize('data_gen', [date_gen,
                                      # use 9999-12-30 instead of 9999-12-31 to avoid the issue: https://github.com/NVIDIA/spark-rapids/issues/10083
                                      TimestampGen(end=datetime(2200, 12, 30, 23, 59, 59, 999999, tzinfo=timezone.utc))
                                      ], ids=idfn)
def test_date_format_maybe_incompat_tz_rules(data_gen, date_format):
    conf = {"spark.rapids.sql.incompatibleDateFormats.enabled": "true"}
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark : unary_op_df(spark, data_gen).selectExpr("date_format(a, '{}')".format(date_format)), conf)


@disable_ansi_mode  # ANSI mode tested separately.
# Reproduce conditions for https://github.com/NVIDIA/spark-rapids/issues/5670
# where we had a failure due to GpuCast canonicalization with timezone.
# In this case it was doing filter after project, the way I get that to happen is by adding in the
# input_file_name(), otherwise filter happens before project.
@allow_non_gpu("CollectLimitExec", "FileSourceScanExec" ,"DeserializeToObjectExec", *non_utc_allow)
@ignore_order()
def test_date_format_mmyyyy_cast_canonicalization(spark_tmp_path):
    data_path = spark_tmp_path + '/CSV_DATA'
    gen = StringGen(pattern='[0][0-9][1][8-9][1-9][1-9]', nullable=False)
    schema = gen.data_type
    with_cpu_session(lambda spark : gen_df(spark, gen, length=100).write.csv(data_path))
    def do_join_cast(spark):
        left = spark.read.csv(data_path)\
            .selectExpr("date_format(to_date(_c0, 'MMyyyy'), 'MM/dd/yyyy') as monthly_reporting_period", "substring_index(substring_index(input_file_name(),'/',-1),'.',1) as filename")
        right = spark.read.csv(data_path).withColumnRenamed("_c0", "r_c0")\
            .selectExpr("date_format(to_date(r_c0, 'MMyyyy'), 'MM/dd/yyyy') as monthly_reporting_period", "substring_index(substring_index(input_file_name(),'/',-1),'.',1) as filename")\
            .withColumnRenamed("monthly_reporting_period", "r_monthly_reporting_period")\
            .withColumnRenamed("filename", "r_filename")
        return left.join(right, left.monthly_reporting_period == right.r_monthly_reporting_period, how='inner')
    assert_gpu_and_cpu_are_equal_collect(do_join_cast)


@allow_non_gpu('DateFormatClass', 'Cast')
@pytest.mark.parametrize('data_gen', date_n_time_gens, ids=idfn)
def test_unsupported_fallback_date_format(data_gen):
    conf = {"spark.rapids.sql.incompatibleDateFormats.enabled": "true"}
    assert_gpu_fallback_collect(
        lambda spark : gen_df(spark, [("a", data_gen)]).selectExpr(
            "date_format(a, a)"),
        "DateFormatClass",
        conf)


@disable_ansi_mode  # Failure cases for ANSI mode are tested separately.
@allow_non_gpu('GetTimestamp')
def test_unsupported_fallback_to_date():
    date_gen = StringGen(pattern="2023-08-01")
    pattern_gen = StringGen(pattern="[M]")
    conf = {"spark.rapids.sql.incompatibleDateFormats.enabled": "true"}
    assert_gpu_fallback_collect(
        lambda spark: gen_df(spark, [("a", date_gen), ("b", pattern_gen)]).selectExpr(
            "to_date(a, b)"),
        'GetTimestamp',
        conf)


# (-62135510400, 253402214400) is the range of seconds that can be represented by timestamp_seconds
# considering the influence of time zone.
ts_float_gen = SetValuesGen(FloatType(), [0.0, -0.0, 1.0, -1.0, 1.234567, -1.234567, 16777215.0, float('inf'), float('-inf'), float('nan')])
seconds_gens = [LongGen(min_val=-62135510400, max_val=253402214400), IntegerGen(), ShortGen(), ByteGen(),
                DoubleGen(min_exp=0, max_exp=32), ts_float_gen, DecimalGen(16, 6), DecimalGen(13, 3), DecimalGen(10, 0), DecimalGen(7, -3), DecimalGen(6, 6)]
@pytest.mark.parametrize('data_gen', seconds_gens, ids=idfn)
@allow_non_gpu(*non_utc_allow)
def test_timestamp_seconds(data_gen):
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark : unary_op_df(spark, data_gen).selectExpr("timestamp_seconds(a)"))

@allow_non_gpu(*non_utc_allow)
def test_timestamp_seconds_long_overflow():
    assert_gpu_and_cpu_error(
        lambda spark : unary_op_df(spark, long_gen).selectExpr("timestamp_seconds(a)").collect(),
        conf={},
        error_message=timestamp_overflow_error_message('long overflow'))

# For Decimal(20, 7) case, the data is both 'Overflow' and 'Rounding necessary', this case is to verify
# that 'Rounding necessary' check is before 'Overflow' check. So we should make sure that every decimal
# value in test data is 'Rounding necessary' by setting full_precision=True to avoid leading and trailing zeros.
# Otherwise, the test data will bypass the 'Rounding necessary' check and throw an 'Overflow' error.
@pytest.mark.parametrize('data_gen', [DecimalGen(7, 7, full_precision=True), DecimalGen(20, 7, full_precision=True)], ids=idfn)
@allow_non_gpu(*non_utc_allow)
def test_timestamp_seconds_rounding_necessary(data_gen):
    assert_gpu_and_cpu_error(
        lambda spark : unary_op_df(spark, data_gen).selectExpr("timestamp_seconds(a)").collect(),
        conf={},
        error_message='Rounding necessary')

@pytest.mark.parametrize('data_gen', [DecimalGen(19, 6), DecimalGen(20, 6)], ids=idfn)
@allow_non_gpu(*non_utc_allow)
def test_timestamp_seconds_decimal_overflow(data_gen):
    assert_gpu_and_cpu_error(
        lambda spark : unary_op_df(spark, data_gen).selectExpr("timestamp_seconds(a)").collect(),
        conf={},
        error_message=timestamp_overflow_error_message('Overflow'))

millis_gens = [LongGen(min_val=-62135410400000, max_val=253402214400000), IntegerGen(), ShortGen(), ByteGen()]
@pytest.mark.parametrize('data_gen', millis_gens, ids=idfn)
@allow_non_gpu(*non_utc_allow)
def test_timestamp_millis(data_gen):
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark : unary_op_df(spark, data_gen).selectExpr("timestamp_millis(a)"))

@allow_non_gpu(*non_utc_allow)
def test_timestamp_millis_long_overflow():
    assert_gpu_and_cpu_error(
        lambda spark : unary_op_df(spark, long_gen).selectExpr("timestamp_millis(a)").collect(),
        conf={},
        error_message=timestamp_overflow_error_message('long overflow'))

micros_gens = [LongGen(min_val=-62135510400000000, max_val=253402214400000000), IntegerGen(), ShortGen(), ByteGen()]
@pytest.mark.parametrize('data_gen', micros_gens, ids=idfn)
@allow_non_gpu(*non_utc_allow)
def test_timestamp_micros(data_gen):
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark : unary_op_df(spark, data_gen).selectExpr("timestamp_micros(a)"))


@pytest.mark.parametrize('parser_policy', ['LEGACY', 'CORRECTED', 'EXCEPTION'], ids=idfn)
def test_date_to_timestamp(parser_policy):
    assert_gpu_and_cpu_are_equal_sql(
        lambda spark : unary_op_df(spark, date_gen),
        "tab",
        "SELECT cast(a as timestamp) from tab",
        conf = {
            "spark.sql.legacy.timeParserPolicy": parser_policy,
            "spark.rapids.sql.incompatibleDateFormats.enabled": True})

# Generate format strings, which are case insensitive and have some garbage rows.
trunc_date_format_gen = StringGen('(?i:YEAR|YYYY|YY|QUARTER|MONTH|MM|MON|WEEK)') \
    .with_special_pattern('invalid', weight=50)
trunc_timestamp_format_gen = StringGen('(?i:YEAR|YYYY|YY|QUARTER|MONTH|MM|MON|WEEK|DAY|DD|HOUR|MINUTE|SECOND|MILLISECOND|MICROSECOND)') \
    .with_special_pattern('invalid', weight=50)

@pytest.mark.parametrize('data_gen', [date_gen], ids=idfn)
@pytest.mark.parametrize('format_gen', [trunc_date_format_gen], ids=idfn)
def test_trunc_date_full_input(data_gen, format_gen):
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark : two_col_df(spark, data_gen, format_gen).selectExpr('trunc(a, b)'))

@allow_non_gpu(*non_utc_tz_allow)
@pytest.mark.parametrize('format_gen', [trunc_timestamp_format_gen], ids=idfn)
@pytest.mark.parametrize('data_gen', [timestamp_gen], ids=idfn)
def test_trunc_timestamp_full_input(format_gen, data_gen):
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark : two_col_df(spark, format_gen, data_gen).selectExpr('date_trunc(a, b)'))

@pytest.mark.parametrize('format_gen', [trunc_date_format_gen], ids=idfn)
def test_trunc_date_single_value(format_gen):
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark : unary_op_df(spark, format_gen).selectExpr('trunc("1980-05-18", a)'))

@allow_non_gpu(*non_utc_tz_allow)
@pytest.mark.parametrize('format_gen', [trunc_timestamp_format_gen], ids=idfn)
def test_trunc_timestamp_single_value(format_gen):
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark : unary_op_df(spark, format_gen).selectExpr(
            'date_trunc(a, "1980-05-18T09:32:05.359")'))

@pytest.mark.parametrize('data_gen', [date_gen], ids=idfn)
def test_trunc_date_single_format(data_gen):
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark : unary_op_df(spark, data_gen).selectExpr(
            'trunc(a, "YEAR")',
            'trunc(a, "YYYY")',
            'trunc(a, "YY")',
            'trunc(a, "QUARTER")',
            'trunc(a, "MONTH")',
            'trunc(a, "MM")',
            'trunc(a, "MON")',
            'trunc(a, "WEEK")',
            'trunc(a, "invalid")'))

@allow_non_gpu(*non_utc_tz_allow)
@pytest.mark.parametrize('data_gen', [timestamp_gen], ids=idfn)
def test_trunc_timestamp_single_format(data_gen):
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark : unary_op_df(spark, data_gen).selectExpr(
            'date_trunc("YEAR", a)',
            'date_trunc("YYYY", a)',
            'date_trunc("YY", a)',
            'date_trunc("QUARTER", a)',
            'date_trunc("MONTH", a)',
            'date_trunc("MM", a)',
            'date_trunc("MON", a)',
            'date_trunc("WEEK", a)',
            'date_trunc("DAY", a)',
            'date_trunc("DD", a)',
            'date_trunc("HOUR", a)',
            'date_trunc("MINUTE", a)',
            'date_trunc("SECOND", a)',
            'date_trunc("MILLISECOND", a)',
            'date_trunc("MICROSECOND", a)',
            'date_trunc("invalid", a)'))

_LONG_MIN_TIMESTAMP_MICROS = -9223372036854775808

# SPARK-56663: Spark 4.2+ throws ArithmeticException for date_trunc at Long.MinValue micros.
_date_trunc_long_min_overflow_formats = [
    pytest.param('YEAR', id='YEAR'),
    pytest.param('MILLISECOND', id='MILLISECOND'),
]

@allow_non_gpu(*non_utc_tz_allow)
@pytest.mark.skipif(not is_spark_420_or_later(),
                    reason='date_trunc Long.MinValue overflow is supported on Spark 4.2+')
@pytest.mark.parametrize('trunc_format', _date_trunc_long_min_overflow_formats)
def test_date_trunc_long_min_value_overflow(trunc_format):
    def run(spark):
        spark.conf.set('spark.rapids.sql.test.validateExecsInGpuPlan', 'GpuProjectExec')
        return spark.sql(
            "select date_trunc('{0}', timestamp_micros({1}L))".format(
                trunc_format, _LONG_MIN_TIMESTAMP_MICROS)).collect()
    assert_gpu_and_cpu_error(run, conf={}, error_message='ArithmeticException')

@allow_non_gpu(*non_utc_tz_allow)
@pytest.mark.skipif(not is_spark_420_or_later(),
                    reason='date_trunc Long.MinValue overflow is supported on Spark 4.2+')
def test_date_trunc_long_min_value_overflow_column_format():
    # Exercise the scalar-timestamp / column-format overload so overflow checks compare
    # equal-length columns instead of a one-row timestamp against a multi-row result.
    def run(spark):
        spark.conf.set('spark.rapids.sql.test.validateExecsInGpuPlan', 'GpuProjectExec')
        return spark.sql(
            "select date_trunc(fmt, timestamp_micros({0}L)) "
            "from values ('YEAR'), ('MILLISECOND') as t(fmt)".format(
                _LONG_MIN_TIMESTAMP_MICROS)).collect()
    assert_gpu_and_cpu_error(run, conf={}, error_message='ArithmeticException')
