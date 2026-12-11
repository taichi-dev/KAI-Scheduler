// Copyright 2026 NVIDIA CORPORATION
// SPDX-License-Identifier: Apache-2.0

// Package queueslot lets a pending PodGroup take another place in its queue's job order.
//
// A PodGroup's own slot is its creation time and ID, the job order's fallback key. The
// SlotAnnotation replaces it with another slot, so swapping the annotation values of two
// pending PodGroups swaps their places without moving any other PodGroup.
package queueslot

import (
	"strings"
	"time"

	"github.com/kai-scheduler/KAI-scheduler/pkg/scheduler/api/common_info"
	"github.com/kai-scheduler/KAI-scheduler/pkg/scheduler/api/podgroup_info"
	"github.com/kai-scheduler/KAI-scheduler/pkg/scheduler/framework"
)

const (
	Name = "queueslot"
	// SlotAnnotation holds a slot as "<RFC3339 time>/<namespace>/<name>".
	SlotAnnotation = "meshy.ai/queue-slot"
)

type slot struct {
	time time.Time
	id   common_info.PodGroupID
}

type queueSlotPlugin struct{}

func New(_ framework.PluginArguments) framework.Plugin {
	return &queueSlotPlugin{}
}

func (p *queueSlotPlugin) Name() string {
	return Name
}

func (p *queueSlotPlugin) OnSessionOpen(ssn *framework.Session) {
	ssn.AddJobOrderFn(JobOrderFn)
}

func (p *queueSlotPlugin) OnSessionClose(_ *framework.Session) {}

// JobOrderFn returns 0 when neither PodGroup holds a slot, leaving the order of those pairs,
// victim order included, to the order functions and fallback after it.
func JobOrderFn(l, r interface{}) int {
	lv := l.(*podgroup_info.PodGroupInfo)
	rv := r.(*podgroup_info.PodGroupInfo)

	ls, lHeld := heldSlot(lv)
	rs, rHeld := heldSlot(rv)
	if !lHeld && !rHeld {
		return 0
	}
	if !lHeld {
		ls = slot{time: lv.CreationTimestamp.Time, id: lv.UID}
	}
	if !rHeld {
		rs = slot{time: rv.CreationTimestamp.Time, id: rv.UID}
	}

	if c := ls.time.Compare(rs.time); c != 0 {
		return c
	}
	return strings.Compare(string(ls.id), string(rs.id))
}

// heldSlot returns the slot in a pending PodGroup's SlotAnnotation. A PodGroup with allocated
// pods holds none, so running jobs keep their own place in victim order.
func heldSlot(pgi *podgroup_info.PodGroupInfo) (slot, bool) {
	if pgi.PodGroup == nil || pgi.GetActiveAllocatedTasksCount() > 0 {
		return slot{}, false
	}
	value, found := pgi.PodGroup.Annotations[SlotAnnotation]
	if !found {
		return slot{}, false
	}
	timestamp, id, found := strings.Cut(value, "/")
	if !found {
		return slot{}, false
	}
	t, err := time.Parse(time.RFC3339, timestamp)
	if err != nil {
		return slot{}, false
	}
	return slot{time: t, id: common_info.PodGroupID(id)}, true
}
