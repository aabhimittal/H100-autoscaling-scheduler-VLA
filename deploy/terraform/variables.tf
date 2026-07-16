variable "region" {
  description = "AWS region with H100 (p5) capacity."
  type        = string
  default     = "us-east-1"
}

variable "cluster_name" {
  description = "EKS cluster name (also the Karpenter discovery tag)."
  type        = string
  default     = "h100sched"
}

variable "k8s_version" {
  description = "Kubernetes control-plane version."
  type        = string
  default     = "1.30"
}

variable "availability_zones" {
  description = "AZs to spread private subnets across. Pick ones with p5 capacity."
  type        = list(string)
  default     = ["us-east-1a", "us-east-1b", "us-east-1c"]
}

variable "karpenter_version" {
  description = "Karpenter Helm chart version."
  type        = string
  default     = "1.0.6"
}

variable "nvidia_device_plugin_version" {
  description = "NVIDIA k8s device plugin chart version."
  type        = string
  default     = "0.16.2"
}
