// SPDX-License-Identifier: MIT
pragma solidity ^0.8.24;

/// @title Objective 3 forecast-to-delivered-settlement audit anchors
/// @notice Time-critical forecasting, optimization, and load flow remain off-chain.
///         This contract stores only compact pre-execution and Merkle-batch commitments.
contract ForecastTradeAudit {
    struct PlanCommitment {
        bytes32 stateCommitment;
        bytes32 pvForecastCommitment;
        bytes32 evForecastCommitment;
        bytes32 uncertaintyCommitment;
        bytes32 scheduleCommitment;
        uint64 logicalTimestamp;
        uint64 committedAtBlock;
        address submitter;
    }

    struct BatchRecord {
        bytes32 merkleRoot;
        string ipfsCid;
        // Exact integer milliwatt-hours (mWh), where 1 kWh = 1,000,000 mWh.
        uint256 sentEnergyMilliwattHours;
        uint256 deliveredEnergyMilliwattHours;
        int256 settlementMicroCurrency;
        uint64 logicalTimestamp;
        uint64 committedAtBlock;
        string schemaVersion;
        address submitter;
    }

    mapping(bytes32 => PlanCommitment) private plans;
    mapping(bytes32 => bool) private planExists;
    mapping(bytes32 => BatchRecord) private batches;
    mapping(bytes32 => bool) private batchExists;

    error AlreadyCommitted(bytes32 identifier);
    error InvalidCommitment();
    error InvalidDeliverySummary();
    error NotFound(bytes32 identifier);

    event PlanCommitted(
        bytes32 indexed intervalId,
        bytes32 indexed scheduleCommitment,
        uint64 logicalTimestamp,
        address indexed submitter
    );

    event BatchRecorded(
        bytes32 indexed batchId,
        bytes32 indexed merkleRoot,
        string ipfsCid,
        uint256 sentEnergyMilliwattHours,
        uint256 deliveredEnergyMilliwattHours,
        int256 settlementMicroCurrency,
        uint64 logicalTimestamp,
        address indexed submitter
    );

    /// @notice Commit forecast inputs and the schedule before delivery is known.
    function commitPlan(
        bytes32 intervalId,
        bytes32 stateCommitment,
        bytes32 pvForecastCommitment,
        bytes32 evForecastCommitment,
        bytes32 uncertaintyCommitment,
        bytes32 scheduleCommitment,
        uint64 logicalTimestamp
    ) external {
        if (planExists[intervalId]) revert AlreadyCommitted(intervalId);
        if (
            intervalId == bytes32(0) ||
            stateCommitment == bytes32(0) ||
            pvForecastCommitment == bytes32(0) ||
            evForecastCommitment == bytes32(0) ||
            uncertaintyCommitment == bytes32(0) ||
            scheduleCommitment == bytes32(0)
        ) revert InvalidCommitment();

        plans[intervalId] = PlanCommitment({
            stateCommitment: stateCommitment,
            pvForecastCommitment: pvForecastCommitment,
            evForecastCommitment: evForecastCommitment,
            uncertaintyCommitment: uncertaintyCommitment,
            scheduleCommitment: scheduleCommitment,
            logicalTimestamp: logicalTimestamp,
            committedAtBlock: uint64(block.number),
            submitter: msg.sender
        });
        planExists[intervalId] = true;
        emit PlanCommitted(intervalId, scheduleCommitment, logicalTimestamp, msg.sender);
    }

    /// @notice Anchor post-delivery evidence represented by one Merkle root and real IPFS CID.
    function recordBatch(
        bytes32 batchId,
        bytes32 merkleRoot,
        string calldata ipfsCid,
        uint256 sentEnergyMilliwattHours,
        uint256 deliveredEnergyMilliwattHours,
        int256 settlementMicroCurrency,
        uint64 logicalTimestamp,
        string calldata schemaVersion
    ) external {
        if (batchExists[batchId]) revert AlreadyCommitted(batchId);
        if (
            batchId == bytes32(0) ||
            merkleRoot == bytes32(0) ||
            bytes(ipfsCid).length == 0 ||
            bytes(schemaVersion).length == 0
        ) revert InvalidCommitment();
        if (deliveredEnergyMilliwattHours > sentEnergyMilliwattHours) {
            revert InvalidDeliverySummary();
        }

        batches[batchId] = BatchRecord({
            merkleRoot: merkleRoot,
            ipfsCid: ipfsCid,
            sentEnergyMilliwattHours: sentEnergyMilliwattHours,
            deliveredEnergyMilliwattHours: deliveredEnergyMilliwattHours,
            settlementMicroCurrency: settlementMicroCurrency,
            logicalTimestamp: logicalTimestamp,
            committedAtBlock: uint64(block.number),
            schemaVersion: schemaVersion,
            submitter: msg.sender
        });
        batchExists[batchId] = true;
        emit BatchRecorded(
            batchId,
            merkleRoot,
            ipfsCid,
            sentEnergyMilliwattHours,
            deliveredEnergyMilliwattHours,
            settlementMicroCurrency,
            logicalTimestamp,
            msg.sender
        );
    }

    function getPlan(bytes32 intervalId) external view returns (PlanCommitment memory) {
        if (!planExists[intervalId]) revert NotFound(intervalId);
        return plans[intervalId];
    }

    function getBatch(bytes32 batchId) external view returns (BatchRecord memory) {
        if (!batchExists[batchId]) revert NotFound(batchId);
        return batches[batchId];
    }

    /// @notice Verify a domain-separated SHA-256 Merkle proof produced off-chain.
    function verifyProof(
        bytes32 leaf,
        bytes32[] calldata siblings,
        bool[] calldata siblingOnLeft,
        bytes32 expectedRoot
    ) external pure returns (bool) {
        if (siblings.length != siblingOnLeft.length) return false;
        bytes32 current = leaf;
        for (uint256 i = 0; i < siblings.length; i++) {
            current = siblingOnLeft[i]
                ? sha256(abi.encodePacked(bytes1(0x01), siblings[i], current))
                : sha256(abi.encodePacked(bytes1(0x01), current, siblings[i]));
        }
        return current == expectedRoot;
    }
}
