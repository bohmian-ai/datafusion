// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.

//! An external sort stays within a small fair pool on a current-thread runtime.

use std::sync::Arc;

use arrow::array::{AsArray, Int32Array, RecordBatch};
use arrow::datatypes::Int32Type;
use arrow_schema::{DataType, Field, Schema};
use datafusion::datasource::MemTable;
use datafusion::execution::runtime_env::RuntimeEnvBuilder;
use datafusion::prelude::{SessionConfig, SessionContext};
use datafusion_common::Result;
use datafusion_execution::memory_pool::FairSpillPool;
use datafusion_physical_plan::collect;

/// About 16 MiB of descending Int32 values sorted through a 4 MiB fair pool
/// with a 1 MiB merge reservation: the sort spills and its merge of spilled
/// and in-memory runs fits the pool.
#[tokio::test]
async fn sort_merges_spilled_runs_within_small_fair_pool() -> Result<()> {
    const ROWS: i32 = 4_000_000;
    const BATCH_ROWS: i32 = 100_000;
    let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
    let batches = (0..ROWS / BATCH_ROWS)
        .map(|batch| {
            let start = batch * BATCH_ROWS;
            let values = (start..start + BATCH_ROWS)
                .map(|row| ROWS - 1 - row)
                .collect::<Int32Array>();
            RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(values)])
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let runtime = RuntimeEnvBuilder::new()
        .with_memory_pool(Arc::new(FairSpillPool::new(4 * 1024 * 1024)))
        .build_arc()?;
    let ctx = SessionContext::new_with_config_rt(
        SessionConfig::new()
            .with_target_partitions(1)
            .with_sort_spill_reservation_bytes(1024 * 1024),
        runtime,
    );
    ctx.register_table(
        "t",
        Arc::new(MemTable::try_new(Arc::clone(&schema), vec![batches])?),
    )?;

    let plan = ctx
        .sql("SELECT id FROM t ORDER BY id")
        .await?
        .create_physical_plan()
        .await?;
    let output = collect(Arc::clone(&plan), ctx.task_ctx()).await?;

    let values = output
        .iter()
        .flat_map(|batch| {
            batch
                .column(0)
                .as_primitive::<Int32Type>()
                .values()
                .to_vec()
        })
        .collect::<Vec<_>>();
    assert_eq!(values, (0..ROWS).collect::<Vec<_>>());
    assert!(plan.metrics().unwrap().spill_count().unwrap() > 0);
    Ok(())
}
