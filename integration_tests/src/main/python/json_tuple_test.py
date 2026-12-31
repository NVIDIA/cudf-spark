# Copyright (c) 2023-2026, NVIDIA CORPORATION.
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

import pytest

from asserts import (assert_gpu_and_cpu_are_equal_collect, assert_gpu_fallback_collect,
                     assert_gpu_and_cpu_are_equal_sql,
                     assert_cpu_and_gpu_are_equal_collect_with_capture)
from data_gen import *
from marks import allow_non_gpu
import spark_session

@pytest.fixture(autouse=True, params=[False, True], ids=['native_off', 'native_on'])
def native(request):
    orig, key = spark_session._orig_conf, 'spark.cudf.sql.expression.native.enabled'
    saved = {k: orig.pop(k) for k in (key, 'spark.rapids.sql.expression.native.enabled') if k in orig}
    orig[key] = str(request.param).lower()
    try:
        spark_session.reset_spark_session_conf()
        yield request.param
    finally:
        orig.pop(key, None)
        orig.update(saved)
        spark_session.reset_spark_session_conf()

def mk_json_str_gen(pattern):
    return StringGen(pattern).with_special_case('').with_special_pattern('.{0,10}')

json_str_patterns = [r'\{"store": \{"fruit": \[\{"weight":\d,"type":"[a-z]{1,9}"\}\], ' \
                     r'"bicycle":\{"price":[1-9]\d\.\d\d,"color":"[a-z]{0,4}"\}\},' \
                     r'"email":"[a-z]{1,5}\@[a-z]{3,10}\.com","owner":"[a-z]{3,8}"\}',
                     r'\{"a": "[a-z]{1,3}", "b\$":"[b-z]{1,3}"\}']

json_int_dict_patterns = [r'\{"1": [1-9]{1,6}, "2": -[1-9]{1,6}, ' \
                          r'"3": \{ "[1-9]{1,6}": [1-9]{1,6}, "-[1,10]": [1-9]{1,6}, '\
                          r'"-45": -[1-9]{1,6}\}\}']

json_whitespace_patterns = [r'\{"\\r\\n":"value\\n!", ' \
                            r'"cheddar\rcheese":"\\n[a-z]{0,10}\\r!", ' \
                            r'"fried\\nchicken":"[a-z]{0,2}\\n[a-z]{0,10}\\r[a-z]{0,2}!",' \
                            r'"fish":"salmon\\r\\ncod"\}']

json_eol_garbage_patterns = [r'\{"store":"Albertsons"\}this should not break',
                             r'\{"1":2\} freedom',
                             r'\{"email":gmail@outlook.com, "2":-5\}gmail better']


@pytest.mark.parametrize('json_str_pattern', json_str_patterns, ids=idfn)
def test_json_tuple(json_str_pattern):
    gen = mk_json_str_gen(json_str_pattern)
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: unary_op_df(spark, gen, length=10).selectExpr(
            'json_tuple(a, "a", "email", "owner", "b", "b$", "b$$")'),
        conf={'spark.sql.parser.escapedStringLiterals': 'true'})

@pytest.mark.parametrize('json_int_dict_pattern', json_int_dict_patterns, ids=idfn)
def test_int_dict_json(json_int_dict_pattern):
    gen = mk_json_str_gen(json_int_dict_pattern)
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: unary_op_df(spark, gen, length=10).selectExpr(
            'json_tuple(a, "1", "2", "-45", "3.-45")'),
        conf={'spark.sql.parser.escapedStringLiterals': 'true'})

@pytest.mark.parametrize('json_whitespace_pattern', json_whitespace_patterns, ids=idfn)
def test_whitespace_json(json_whitespace_pattern):
    gen = mk_json_str_gen(json_whitespace_pattern)
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: unary_op_df(spark, gen, length=10).selectExpr(
            'json_tuple(a, "\\r\\n", "fish", "fried\\nchicken", "cheddar\\rcheese")'),
        conf={'spark.sql.parser.escapedStringLiterals': 'true'})

@pytest.mark.parametrize('json_eol_garbage_pattern', json_eol_garbage_patterns, ids=idfn)
def test_json_eol_garbage_json(json_eol_garbage_pattern):
    gen = mk_json_str_gen(json_eol_garbage_pattern)
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: unary_op_df(spark, gen, length=10).selectExpr(
            'json_tuple(a, "store", "email", "1", "cheddar\\rcheese")'),
        conf={'spark.sql.parser.escapedStringLiterals': 'true'})

def test_json_tuple_select_non_generator_col():
    gen = StringGen(pattern="{\"Zipcode\":\"abc\",\"ZipCodeType\":\"STANDARD\",\"City\":\"PARC PARQUE\",\"State\":\"PR\"}")
    assert_gpu_and_cpu_are_equal_sql(
        lambda spark : gen_df(spark, [('a', gen)]),
            'table',
            'select a, json_tuple(a, \"Zipcode\", \"ZipCodeType\", \"City\", \"State\") from table',
        conf={'spark.sql.parser.escapedStringLiterals': 'true'})

@allow_non_gpu('GenerateExec', 'JsonTuple')
@pytest.mark.parametrize('json_str_pattern', json_str_patterns, ids=idfn)
def test_json_tuple_with_large_number_of_fields_fallback(json_str_pattern):
    gen = mk_json_str_gen(json_str_pattern)
    assert_gpu_fallback_collect(
        lambda spark: unary_op_df(spark, gen, length=10).selectExpr(
            'json_tuple(a, "a", "email", "owner", "bicycle", "b", "aa", "ab", "type", "color", "name", \
                           "weight", "x", "y", "z", "category", "address", "phone", "mobile", "aaa", "c", \
                           "date", "time", "second", "d", "abc", "e", "hour", "minute", "when", "what", \
                           "location", "city", "country", "zip", "code", "region", "state", "street", "block", "loc", \
                           "height", "h", "author", "title", "price", "isbn", "book", "rating", "score", "popular")'),
        "JsonTuple",
        conf={'spark.sql.parser.escapedStringLiterals': 'true'})

@pytest.mark.parametrize('json_str_pattern', json_str_patterns, ids=idfn)
def test_json_tuple_with_special_characters(json_str_pattern):
    gen = mk_json_str_gen(json_str_pattern)
    special_characters = ['.', '[', ']', '{', '}', '\\\\', '\'', '\\\"']
    for special_character in special_characters:
        assert_gpu_and_cpu_are_equal_collect(
            lambda spark: unary_op_df(spark, gen, length=10).selectExpr(
                'json_tuple(a, "a", "a' + special_character + '")'),
            conf={'spark.sql.parser.escapedStringLiterals': 'true'})

def test_json_tuple_with_slash_backslash():
    schema = StructType([StructField("jsonStr", StringType())])
    data = [['{"url":"https:\/\/www.nvidia.com\/1\/pic\/-1234.jpg","item":[],"info":{"id":12345}}'],
            ['{"info":[{"foo":0}],"from":"bar","url":[{"title":"测试\\\\\测试 测试","value_3":"测试;测试;测试"}]}'],
            ['{"number":"1234567890","info":[{"foo":0}],"from":"bar"}']]
    
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.createDataFrame(data, schema).selectExpr(
            'json_tuple(jsonStr, "url", "info")'),
        conf={'spark.sql.parser.escapedStringLiterals': 'true'})

@pytest.mark.parametrize('fields', [
    "CAST(NULL AS STRING), '', 'k'",
    "'', CAST(NULL AS STRING), 'k'",
    "'', 'k', CAST(NULL AS STRING)",
    "CAST(NULL AS STRING), '', CAST(NULL AS STRING), 'k', ''",
    "CAST(NULL AS STRING)",
    "CAST(NULL AS STRING), CAST(NULL AS STRING)",
    "'', 'k', '', 'k', 'missing'",
], ids=['null-first', 'null-middle', 'null-last', 'multiple-nulls',
        'null-only', 'all-null', 'valid-duplicates'])
@pytest.mark.parametrize('batch_size', [1024, 1024 * 1024])
def test_json_tuple_null_field_names(fields, batch_size, native):
    # SQL NULL must not match the empty key; preserve every requested output position.
    # Duplicate keys also retain json_tuple's last-non-null matching policy.
    data = [
        ('{"":"empty key","k":"ordinary"}',),
        ('{"k":"ordinary"}',),
        (None,),
        ('{"":"first","":"last","":null,"k":"ordinary"}',),
        ('{"":null,"k":null}',),
        ('{}',),
        ('not json',),
        (r'{"":"\uD800","k":1,"":"ok"}',),
        ('{"":{"nested":1},"k":[1,2]}',),
    ] * 32
    schema = StructType([StructField('j', StringType())])
    assert_cpu_and_gpu_are_equal_collect_with_capture(
        lambda spark: spark.createDataFrame(data, schema).selectExpr(
            'j', 'json_tuple(j, {})'.format(fields)),
        exist_classes='GpuGenerateExec,' + ('GpuNativeJsonTuple' if native else 'GpuJsonTuple'),
        non_exist_classes='GpuCpuBridgeExpression,' + ('GpuJsonTuple' if native else 'GpuNativeJsonTuple'),
        conf={'spark.rapids.sql.batchSizeBytes': str(batch_size)},
        require_non_empty=True)

@pytest.mark.parametrize('fields', ['"a", "b"', '"b"'], ids=['a-and-b', 'b-only'])
def test_json_tuple_lone_surrogate_invalidates_tuple(fields):
    # Spark writes every requested scalar string in a tuple row. A lone or broken surrogate in
    # any requested scalar string nulls the whole row, even when a later duplicate supplies a
    # valid value. Strings nested in arrays or objects keep their JSON escapes, so those
    # siblings survive, and unrequested fields have no effect.
    data = [
        (r'{"a":"\uD800","b":1}',),
        (r'{"a":"\uD800","a":2,"b":1}',),
        (r'{"b":1,"a":"\uDC00"}',),
        (r'{"a":null,"b":1}',),
        (r'{"a":["\uD800"],"b":1}',),
        (r'{"a":{"x":"\uDC00"},"b":1}',),
        (r'{"a":2,"b":"\uD800"}',),
        (r'{"a":"\uD83D\uDE00","b":1}',),
        (r'{"a":"\uD800\uDC00","b":1}',),
        (r'{"a":1,"b":2,"a":"\uD800"}',),
    ] * 8
    schema = StructType([StructField("j", StringType())])
    assert_cpu_and_gpu_are_equal_collect_with_capture(
        lambda spark: spark.createDataFrame(data, schema=schema).selectExpr(
            'j', 'json_tuple(j, {})'.format(fields)),
        exist_classes='GpuGenerateExec',
        require_non_empty=True)
